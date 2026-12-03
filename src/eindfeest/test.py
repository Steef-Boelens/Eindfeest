import math
import threading

import mido
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
BLOCK_SIZE = 128  # Kleine buffer voor lage delay
RELEASE_SECONDS = 0.025  # Korte, strakke release zonder pop of merkbare delay
ATTACK_SECONDS = 0.003  # Ultrakorte attack tegen start-klik

# Pas deze noten aan naar jouw custom noten (bijv. pads/toetsen in Custom Mode)
# Standaard staan hier MIDI-noten 36 t/m 43 (C1 t/m G1) als drum-noten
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

# Optioneel: alleen reageren op een specifiek MIDI-kanaal (0-15), of None voor alle kanalen
CUSTOM_CHANNEL: int | None = None

active_notes: set[int] = set()
current_freq: float = 440.0
target_freq: float = 440.0
envelope: float = 0.0
phase: float = 0.0

# Actieve drum-voices: lijst van dicts met fase/teller/velocity/type
drum_voices: list[dict] = []
rng = np.random.default_rng()
lock = threading.Lock()


def midi_note_to_freq(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def trigger_drum(drum_type: str, velocity: int) -> None:
    amp = np.clip(velocity / 127.0, 0.05, 1.0)
    with lock:
        drum_voices.append(
            {
                "type": drum_type,
                "amp": amp,
                "pos": 0,
                "phase": 0.0,
            }
        )


def render_drum_voices(frames: int) -> np.ndarray:
    buf = np.zeros(frames, dtype=np.float32)
    with lock:
        if not drum_voices:
            return buf

        remaining: list[dict] = []
        for v in drum_voices:
            d_type = v["type"]
            amp = v["amp"]
            pos = v["pos"]
            p = v["phase"]

            t = (np.arange(frames, dtype=np.float32) + pos) / SAMPLE_RATE

            if d_type == "kick":
                # Pitch-sweep van ~140 Hz naar ~45 Hz + snelle decay
                freq = 45.0 + 95.0 * np.exp(-t * 28.0)
                dp = (2.0 * math.pi * freq) / SAMPLE_RATE
                phases = p + np.cumsum(dp)
                env = np.exp(-t * 14.0)
                wave = np.sin(phases) * env * amp * 1.1
                v["phase"] = float(phases[-1] % (2.0 * math.pi))
                max_len = int(0.35 * SAMPLE_RATE)

            elif d_type == "snare":
                tone = np.sin(2.0 * math.pi * 185.0 * t) * np.exp(-t * 22.0) * 0.45
                noise = (
                    rng.standard_normal(frames).astype(np.float32)
                    * np.exp(-t * 18.0)
                    * 0.85
                )
                wave = (tone + noise) * amp
                max_len = int(0.25 * SAMPLE_RATE)

            elif d_type == "hihat_closed":
                noise = rng.standard_normal(frames).astype(np.float32)
                # Hoog-pass achtig verschil voor een strakke hi-hat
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
                # Korte burst-envelope voor clap-karakter
                burst = np.exp(-((t % 0.012) * 160.0)) * np.exp(-t * 16.0)
                wave = noise * burst * amp * 0.9
                max_len = int(0.22 * SAMPLE_RATE)

            elif d_type == "rim":
                click = np.sin(2.0 * math.pi * 420.0 * t) * np.exp(-t * 65.0)
                noise = (
                    rng.standard_normal(frames).astype(np.float32)
                    * np.exp(-t * 70.0)
                    * 0.35
                )
                wave = (click + noise) * amp * 0.85
                max_len = int(0.07 * SAMPLE_RATE)

            else:  # tom_low / tom_high
                base_f = 95.0 if d_type == "tom_low" else 145.0
                freq = base_f + 50.0 * np.exp(-t * 20.0)
                dp = (2.0 * math.pi * freq) / SAMPLE_RATE
                phases = p + np.cumsum(dp)
                env = np.exp(-t * 12.0)
                wave = np.sin(phases) * env * amp * 0.95
                v["phase"] = float(phases[-1] % (2.0 * math.pi))
                max_len = int(0.28 * SAMPLE_RATE)

            buf += wave
            v["pos"] = pos + frames
            if v["pos"] < max_len:
                remaining.append(v)

        drum_voices[:] = remaining

    return buf


def audio_callback(outdata: np.ndarray, frames: int, time_info, status) -> None:
    global current_freq, target_freq, envelope, phase

    with lock:
        has_notes = len(active_notes) > 0
        t_freq = target_freq

    # Directe toonhoogte zonder trage glide (voorkomt vertraging bij snel spelen)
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

    synth_wave = np.sin(phases) * envs * 0.35
    drum_wave = render_drum_voices(frames)

    mixed = np.tanh((synth_wave + drum_wave) * 1.1) * 0.65
    outdata[:, 0] = mixed.astype(np.float32)


def main() -> None:
    global target_freq

    midi_in_name = next(
        (n for n in mido.get_input_names() if "Launchkey" in n and "DAW" not in n),
        None,
    )
    if not midi_in_name:
        raise RuntimeError("Geen Launchkey MIDI-input gevonden.")

    in_port = mido.open_input(midi_in_name)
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
        print(
            f"Actief op '{midi_in_name}' (lage latency). Custom drum-noten: {list(CUSTOM_DRUM_NOTES.keys())}"
        )

        for msg in in_port:
            if (
                CUSTOM_CHANNEL is not None
                and getattr(msg, "channel", None) != CUSTOM_CHANNEL
            ):
                continue

            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in CUSTOM_DRUM_NOTES:
                    trigger_drum(CUSTOM_DRUM_NOTES[msg.note], msg.velocity)
                else:
                    with lock:
                        active_notes.add(msg.note)
                        target_freq = midi_note_to_freq(msg.note)

            elif msg.type == "note_off" or (
                msg.type == "note_on" and msg.velocity == 0
            ):
                with lock:
                    active_notes.discard(msg.note)

    except KeyboardInterrupt:
        print("\nAfsluiten...")
    finally:
        stream.stop()
        stream.close()
        in_port.close()


if __name__ == "__main__":
    main()
