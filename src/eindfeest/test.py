import math
import threading
import time
import mido
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
BLOCK_SIZE = 128
RELEASE_SECONDS = 0.025
ATTACK_SECONDS = 0.003

RIGHTMOST_KNOB_CC = 28
RIGHTMOST_KNOB_REL_CC = 92

ECHO_KNOB_CC = 27
ECHO_KNOB_REL_CC = 91
AUTO_DETECT_KNOBS = True

CUSTOM_DRUM_NOTES: dict[int, str] = {
    36: "kick",
    37: "rim",
    38: "snare",
    39: "clap",
    40: "tom_low",
    41: "tom_high",
    42: "hihat_closed",
    43: "hihat_open",
}

FALLBACK_PAD_LEDS: list[int] = [
    0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67,
    0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77,
    0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
]

FULL_RAINBOW_COLORS: list[int] = [
    5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 19, 21, 23, 25, 27,
    29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 57, 61, 65,
    69, 73, 79, 85, 91, 97, 105, 113, 121, 127,
]

CUSTOM_CHANNEL: int | None = None

VOICE_TRIGGER_NOTES: dict[int, str] = {
    44: "biem",
    45: "bruh",
}

active_notes: set[int] = set()
current_freq: float = 440.0
target_freq: float = 440.0
envelope: float = 0.0
phase: float = 0.0
master_volume: float = 0.65
echo_amount: float = 0.25

MAX_ECHO_SAMPLES = int(1.2 * SAMPLE_RATE)
echo_buffer = np.zeros(MAX_ECHO_SAMPLES, dtype=np.float32)
echo_write_pos: int = 0

drum_voices: list[dict] = []
rng = np.random.default_rng()
lock = threading.Lock()


def hsv_to_7bit_rgb(hue_deg: float, sat: float = 1.0, val: float = 1.0) -> tuple[int, int, int]:
    h = (hue_deg % 360.0) / 60.0
    i = int(h)
    f = h - i
    p = val * (1.0 - sat)
    q = val * (1.0 - sat * f)
    t = val * (1.0 - sat * (1.0 - f))

    if i == 0:
        r, g, b = val, t, p
    elif i == 1:
        r, g, b = q, val, p
    elif i == 2:
        r, g, b = p, val, t
    elif i == 3:
        r, g, b = p, q, val
    elif i == 4:
        r, g, b = t, p, val
    else:
        r, g, b = val, p, q

    return (
        int(np.clip(round(r * 127), 0, 127)),
        int(np.clip(round(g * 127), 0, 127)),
        int(np.clip(round(b * 127), 0, 127)),
    )


def build_biem_buffer(sr: int = SAMPLE_RATE) -> np.ndarray:
    dur = 0.22
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    f0 = 95.0 + 215.0 * np.exp(-t * 24.0)
    ph = 2.0 * math.pi * np.cumsum(f0) / sr
    tone = np.sin(ph) + 0.45 * np.sin(2.0 * ph) + 0.25 * np.sin(3.0 * ph)
    click = np.exp(-t * 90.0) * np.sin(2.0 * math.pi * 160.0 * t)
    env = np.minimum(1.0, t / 0.005) * np.exp(-t * 13.0)
    out = (tone * 0.55 + click * 0.5) * env
    return np.tanh(out * 1.4).astype(np.float32)


def build_bruh_buffer(sr: int = SAMPLE_RATE) -> np.ndarray:
    dur = 0.34
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    f0 = 68.0 + 87.0 * np.exp(-t * 8.5)
    ph = 2.0 * math.pi * np.cumsum(f0) / sr
    saw_like = (
        np.sin(ph)
        + 0.65 * np.sin(2.0 * ph)
        + 0.40 * np.sin(3.0 * ph)
        + 0.25 * np.sin(4.0 * ph)
    )
    breath = rng.standard_normal(len(t)).astype(np.float32) * 0.14 * np.exp(-t * 6.0)
    attack = np.minimum(1.0, t / 0.015)
    release = np.exp(-np.maximum(0.0, t - 0.14) * 14.0)
    env = attack * release
    out = (saw_like * 0.42 + breath) * env
    return np.tanh(out * 1.3).astype(np.float32)


SAMPLE_BUFFERS: dict[str, np.ndarray] = {
    "biem": build_biem_buffer(),
    "bruh": build_bruh_buffer(),
}


def midi_note_to_freq(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def send_led_color_alternative(out_ports: list, targets: set[int], color_val: int, hue_deg: float) -> None:
    """Alternatieve LED-aansturing via alle kanalen, CC én dubbele SysEx-headers (0x13 & 0x14)."""
    vel = int(np.clip(color_val, 1, 127))
    r, g, b = hsv_to_7bit_rgb(hue_deg)

    for port in out_ports:
        for idx in targets:
            idx_safe = int(np.clip(idx, 0, 127))
            # Stuur op alle 16 kanalen zowel Note On als Control Change
            for ch in range(16):
                try:
                    port.send(mido.Message("note_on", note=idx_safe, velocity=vel, channel=ch))
                except Exception:
                    pass
                try:
                    port.send(mido.Message("control_change", control=idx_safe, value=vel, channel=ch))
                except Exception:
                    pass

            # Probeer zowel Mini (0x13) als MK3/MK4 (0x14) RGB SysEx
            for model_id in (0x13, 0x14):
                try:
                    port.send(
                        mido.Message(
                            "sysex",
                            data=[0x00, 0x20, 0x29, 0x02, model_id, 0x0E, idx_safe, r, g, b],
                        )
                    )
                except Exception:
                    pass


def play_rainbow_startup(out_ports: list, drum_notes: list[int]) -> None:
    if not out_ports:
        return
    targets = {int(np.clip(n, 0, 127)) for n in drum_notes}
    targets.update(FALLBACK_PAD_LEDS)
    total = len(FULL_RAINBOW_COLORS)
    for idx, color_val in enumerate(FULL_RAINBOW_COLORS):
        hue = (idx / max(1, total)) * 360.0
        send_led_color_alternative(out_ports, targets, color_val, hue)
        time.sleep(0.03)


def set_random_drum_led_color(out_ports: list, note: int, drum_order_idx: int) -> None:
    if not out_ports:
        return
    idx = int(rng.integers(0, len(FULL_RAINBOW_COLORS)))
    color_val = FULL_RAINBOW_COLORS[idx]
    hue = float(rng.uniform(0.0, 360.0))
    targets = {int(np.clip(note, 0, 127))}
    if 0 <= drum_order_idx < len(FALLBACK_PAD_LEDS):
        targets.add(FALLBACK_PAD_LEDS[drum_order_idx])
    send_led_color_alternative(out_ports, targets, color_val, hue)


def trigger_drum(drum_type: str, velocity: int) -> None:
    amp = np.clip(velocity / 127.0, 0.05, 1.0)
    with lock:
        drum_voices.append({
            "kind": "drum",
            "type": drum_type,
            "amp": amp,
            "pos": 0,
            "phase": 0.0,
        })


def trigger_sample(sample_name: str, velocity: int) -> None:
    buf = SAMPLE_BUFFERS.get(sample_name)
    if buf is None:
        return
    amp = np.clip(velocity / 127.0, 0.1, 1.0)
    with lock:
        drum_voices.append({
            "kind": "sample",
            "buf": buf,
            "amp": amp,
            "pos": 0,
        })


def update_master_volume_from_cc(control: int, value: int, is_relative: bool = False) -> None:
    global master_volume
    with lock:
        if is_relative:
            delta = value - 64
            if delta == 0:
                return
            master_volume = float(np.clip(master_volume + delta * 0.03, 0.0, 1.2))
        else:
            master_volume = float(np.clip((value / 127.0) * 1.2, 0.0, 1.2))
        vol = master_volume
    print(f"Volume (CC {control}): {int(round((vol / 1.2) * 100))}% ({vol:.2f})")


def update_echo_from_cc(control: int, value: int, is_relative: bool = False) -> None:
    global echo_amount
    with lock:
        if is_relative:
            delta = value - 64
            if delta == 0:
                return
            echo_amount = float(np.clip(echo_amount + delta * 0.03, 0.0, 0.85))
        else:
            echo_amount = float(np.clip((value / 127.0) * 0.85, 0.0, 0.85))
        ech = echo_amount
    print(f"Echo (CC {control}): {int(round((ech / 0.85) * 100))}% ({ech:.2f})")


def trigger_control_sound(control: int, value: int) -> None:
    norm = np.clip(value / 127.0, 0.0, 1.0)
    cc_offset = ((control % 12) - 6) * 25.0
    freq = np.clip(180.0 + norm * 520.0 + cc_offset, 90.0, 1400.0)
    amp = 0.10 + norm * 0.25

    with lock:
        drum_voices.append({
            "kind": "cc_blip",
            "freq": float(freq),
            "amp": float(amp),
            "pos": 0,
            "phase": 0.0,
        })


def render_drum_voices(frames: int) -> np.ndarray:
    buf = np.zeros(frames, dtype=np.float32)
    with lock:
        if not drum_voices:
            return buf

        remaining: list[dict] = []
        for v in drum_voices:
            kind = v.get("kind")

            if kind == "sample":
                src: np.ndarray = v["buf"]
                pos: int = v["pos"]
                amp: float = v["amp"]
                end = min(len(src), pos + frames)
                if end > pos:
                    n = end - pos
                    buf[:n] += src[pos:end] * amp * 1.15
                v["pos"] = end
                if end < len(src):
                    remaining.append(v)
                continue

            if kind == "cc_blip":
                pos = v["pos"]
                p = v["phase"]
                freq = v["freq"]
                amp = v["amp"]
                t = (np.arange(frames, dtype=np.float32) + pos) / SAMPLE_RATE
                phases = p + 2.0 * math.pi * freq * t
                env = np.minimum(1.0, t / 0.004) * np.exp(-t * 38.0)
                wave = (np.sin(phases) + 0.25 * np.sin(2.0 * phases)) * env * amp
                v["phase"] = float((phases[-1] + 2.0 * math.pi * freq / SAMPLE_RATE) % (2.0 * math.pi))
                buf += wave
                v["pos"] = pos + frames
                if v["pos"] < int(0.08 * SAMPLE_RATE):
                    remaining.append(v)
                continue

            d_type = v["type"]
            amp = v["amp"]
            pos = v["pos"]
            p = v["phase"]

            t = (np.arange(frames, dtype=np.float32) + pos) / SAMPLE_RATE

            if d_type == "kick":
                freq = 45.0 + 95.0 * np.exp(-t * 28.0)
                dp = (2.0 * math.pi * freq) / SAMPLE_RATE
                phases = p + np.cumsum(dp)
                env = np.exp(-t * 14.0)
                wave = np.sin(phases) * env * amp * 1.25
                v["phase"] = float(phases[-1] % (2.0 * math.pi))
                max_len = int(0.35 * SAMPLE_RATE)

            elif d_type == "snare":
                tone = np.sin(2.0 * math.pi * 185.0 * t) * np.exp(-t * 22.0) * 0.45
                noise = rng.standard_normal(frames).astype(np.float32) * np.exp(-t * 18.0) * 0.85
                wave = (tone + noise) * amp
                max_len = int(0.25 * SAMPLE_RATE)

            elif d_type == "hihat_closed":
                noise = rng.standard_normal(frames).astype(np.float32)
                hp = np.empty_like(noise)
                hp[0] = noise[0]
                hp[1:] = noise[1:] - 0.82 * noise[:-1]
                env = np.exp(-t * 55.0)
                wave = hp * env * amp * 0.7
                max_len = int(0.08 * SAMPLE_RATE)

            elif d_type == "hihat_open":
                noise = rng.standard_normal(frames).astype(np.float32)
                hp = np.empty_like(noise)
                hp[0] = noise[0]
                hp[1:] = noise[1:] - 0.80 * noise[:-1]
                env = np.exp(-t * 9.0)
                wave = hp * env * amp * 0.65
                max_len = int(0.35 * SAMPLE_RATE)

            elif d_type == "clap":
                noise = rng.standard_normal(frames).astype(np.float32)
                burst = np.exp(-((t % 0.012) * 160.0)) * np.exp(-t * 16.0)
                wave = noise * burst * amp * 0.9
                max_len = int(0.22 * SAMPLE_RATE)

            elif d_type == "rim":
                click = np.sin(2.0 * math.pi * 420.0 * t) * np.exp(-t * 65.0)
                noise = rng.standard_normal(frames).astype(np.float32) * np.exp(-t * 70.0) * 0.35
                wave = (click + noise) * amp * 0.85
                max_len = int(0.07 * SAMPLE_RATE)

            else:
                base_f = 95.0 if d_type == "tom_low" else 145.0
                freq = base_f + 50.0 * np.exp(-t * 20.0)
                dp = (2.0 * math.pi * freq) / SAMPLE_RATE
                phases = p + np.cumsum(dp)
                env = np.exp(-t * 12.0)
                low_factor = 1.25 if d_type == "tom_low" else 1.0
                wave = np.sin(phases) * env * amp * 0.95 * low_factor
                v["phase"] = float(phases[-1] % (2.0 * math.pi))
                max_len = int(0.28 * SAMPLE_RATE)

            buf += wave
            v["pos"] = pos + frames
            if v["pos"] < max_len:
                remaining.append(v)

        drum_voices[:] = remaining

    return buf


def apply_echo(dry_signal: np.ndarray, frames: int, ech: float) -> np.ndarray:
    global echo_write_pos

    delay_samples = int(0.24 * SAMPLE_RATE)
    delay_samples = max(1, min(delay_samples, MAX_ECHO_SAMPLES - 1))

    idx = (np.arange(frames) + echo_write_pos - delay_samples) % MAX_ECHO_SAMPLES
    delayed = echo_buffer[idx]

    wet_out = delayed * ech
    feedback_in = dry_signal + delayed * (ech * 0.65)

    end_pos = echo_write_pos + frames
    if end_pos <= MAX_ECHO_SAMPLES:
        echo_buffer[echo_write_pos:end_pos] = np.clip(feedback_in, -1.5, 1.5)
    else:
        first = MAX_ECHO_SAMPLES - echo_write_pos
        echo_buffer[echo_write_pos:] = np.clip(feedback_in[:first], -1.5, 1.5)
        echo_buffer[: frames - first] = np.clip(feedback_in[first:], -1.5, 1.5)

    echo_write_pos = end_pos % MAX_ECHO_SAMPLES
    return dry_signal + wet_out


def audio_callback(outdata: np.ndarray, frames: int, time_info, status) -> None:
    global current_freq, target_freq, envelope, phase

    with lock:
        has_notes = len(active_notes) > 0
        t_freq = target_freq
        vol = master_volume
        ech = echo_amount

    current_freq = t_freq

    step_up = 1.0 / max(1.0, ATTACK_SECONDS * SAMPLE_RATE)
    step_down = 1.0 / max(1.0, RELEASE_SECONDS * SAMPLE_RATE)

    t = np.arange(frames, dtype=np.float32)
    if has_notes:
        envs = np.minimum(1.0, envelope + (t + 1) * step_up)
    else:
        envs = np.maximum(0.0, envelope - (t + 1) * step_down)
    envelope = float(envs[-1])

    phases = phase + (2.0 * math.pi * current_freq / SAMPLE_RATE) * (t + 1)
    phase = float(phases[-1] % (2.0 * math.pi))

    low_boost = min(2.2, max(1.0, 200.0 / max(current_freq, 40.0)))
    fundamental = np.sin(phases)
    overtone = 0.18 * np.sin(2.0 * phases)
    synth_wave = (fundamental + overtone) * envs * 0.35 * low_boost

    drum_wave = render_drum_voices(frames)
    dry_mixed = synth_wave + drum_wave
    echoed = apply_echo(dry_mixed, frames, ech)

    mixed = np.tanh(echoed * 1.1) * vol
    outdata[:, 0] = mixed.astype(np.float32)


def find_launchkey_input(inputs: list[str]) -> str | None:
    for candidate in [
        next((n for n in inputs if "launchkey" in n.lower() and "daw" not in n.lower()), None),
        next((n for n in inputs if "launchkey" in n.lower()), None),
        next((n for n in inputs if "mk4" in n.lower()), None),
    ]:
        if candidate:
            return candidate
    return None


def find_launchkey_outputs(outputs: list[str]) -> list[str]:
    return [
        n for n in outputs
        if any(k in n.lower() for k in ("launchkey", "mk4"))
    ]


def main() -> None:
    global target_freq

    inputs = mido.get_input_names()
    outputs = mido.get_output_names()
    print("Beschikbare MIDI inputs:", inputs)
    print("Beschikbare MIDI outputs:", outputs)

    midi_in_name = find_launchkey_input(inputs)
    if not midi_in_name:
        raise RuntimeError(
            "Geen Launchkey MIDI-input gevonden. Controleer de USB-kabel en of geen ander programma de poort blokkeert."
        )

    out_names = find_launchkey_outputs(outputs)
    in_port = mido.open_input(midi_in_name)
    out_ports = []
    daw_ports = []

    for name in out_names:
        try:
            p = mido.open_output(name)
            out_ports.append(p)
            if "daw" in name.lower():
                daw_ports.append(p)
        except Exception as exc:
            print(f"Kon output '{name}' niet openen: {exc}")

    for dp in daw_ports:
        try:
            dp.send(mido.Message.from_bytes([0x9F, 0x0C, 0x7F]))
            dp.send(mido.Message.from_bytes([0xB6, 0x54, 0x01]))
        except Exception:
            pass

    drum_order = {note: idx for idx, note in enumerate(CUSTOM_DRUM_NOTES.keys())}

    stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        dtype="float32",
        latency="low",
        callback=audio_callback,
    )

    try:
        stream.start()
        play_rainbow_startup(out_ports, list(CUSTOM_DRUM_NOTES.keys()))
        print(f"Actief op '{midi_in_name}' | Alternatieve LED-aansturing actief.")

        for msg in in_port:
            if CUSTOM_CHANNEL is not None and getattr(msg, "channel", None) != CUSTOM_CHANNEL:
                continue

            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in VOICE_TRIGGER_NOTES:
                    trigger_sample(VOICE_TRIGGER_NOTES[msg.note], msg.velocity)
                elif msg.note in CUSTOM_DRUM_NOTES:
                    trigger_drum(CUSTOM_DRUM_NOTES[msg.note], msg.velocity)
                    set_random_drum_led_color(out_ports, msg.note, drum_order[msg.note])
                else:
                    with lock:
                        active_notes.add(msg.note)
                        target_freq = midi_note_to_freq(msg.note)

            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                with lock:
                    active_notes.discard(msg.note)

            elif msg.type == "control_change":
                if msg.control == RIGHTMOST_KNOB_CC:
                    update_master_volume_from_cc(msg.control, msg.value, is_relative=False)
                elif msg.control == RIGHTMOST_KNOB_REL_CC:
                    update_master_volume_from_cc(msg.control, msg.value, is_relative=True)
                elif msg.control == ECHO_KNOB_CC:
                    update_echo_from_cc(msg.control, msg.value, is_relative=False)
                elif msg.control == ECHO_KNOB_REL_CC:
                    update_echo_from_cc(msg.control, msg.value, is_relative=True)
                else:
                    if AUTO_DETECT_KNOBS and msg.control in range(21, 29):
                        print(f"Let op: CC {msg.control} gedraaid (waarde {msg.value}).")
                    trigger_control_sound(msg.control, msg.value)

    except KeyboardInterrupt:
        print("\nAfsluiten...")
    finally:
        for dp in daw_ports:
            try:
                dp.send(mido.Message.from_bytes([0xB6, 0x54, 0x00]))
                dp.send(mido.Message.from_bytes([0x9F, 0x0C, 0x00]))
            except Exception:
                pass
        for p in out_ports:
            p.close()
        stream.stop()
        stream.close()
        in_port.close()


if __name__ == "__main__":
    main()