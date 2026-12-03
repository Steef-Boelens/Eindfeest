import mido
def main(): 
    pass

print("Beschikbare MIDI inputs:", mido.get_input_names())
print("Beschikbare MIDI outputs:", mido.get_output_names())

# Pas de poortnamen aan op basis van de output hierboven:
# Meestal gebruik je de gewone MIDI-poort voor toetsen/pads en de DAW-poort voor DAW-modus.
MIDI_IN_NAME = next((n for n in mido.get_input_names() if "Launchkey" in n and "DAW" not in n), None)
DAW_OUT_NAME = next((n for n in mido.get_output_names() if "Launchkey" in n and "DAW" in n), None)
SYNTH_OUT_NAME = None  # Bijv. naam van een virtuele MIDI-kabel of software-synth

if not MIDI_IN_NAME:
    raise RuntimeError("Geen Launchkey MIDI-input gevonden.")

in_port = mido.open_input(MIDI_IN_NAME)
daw_out = mido.open_output(DAW_OUT_NAME) if DAW_OUT_NAME else None
synth_out = mido.open_output(SYNTH_OUT_NAME) if SYNTH_OUT_NAME else None

try:
    # Optioneel: DAW-modus inschakelen via DAW Out (9Fh 0Ch 7Fh -> decimaal 159, 12, 127)
    if daw_out:
        daw_out.send(mido.Message.from_bytes([0x9F, 0x0C, 0x7F]))

    print(f"Luisteren op '{MIDI_IN_NAME}'... Druk op Ctrl+C om te stoppen.")
    for msg in in_port:
        if msg.type == "note_on" and msg.velocity > 0:
            print(f"Noot AAN: note={msg.note}, velocity={msg.velocity}, kanaal={msg.channel + 1}")
            if synth_out:
                synth_out.send(msg)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            print(f"Noot UIT: note={msg.note}, kanaal={msg.channel + 1}")
            if synth_out:
                synth_out.send(mido.Message("note_off", note=msg.note, velocity=0, channel=msg.channel))
        elif msg.type == "control_change":
            print(f"CC: control={msg.control}, value={msg.value}, kanaal={msg.channel + 1}")

except KeyboardInterrupt:
    print("\nAfsluiten...")
finally:
    if daw_out:
        # Terug naar Standalone-modus (9Fh 0Ch 00h -> decimaal 159, 12, 0)
        daw_out.send(mido.Message.from_bytes([0x9F, 0x0C, 0x00]))
        daw_out.close()
    if synth_out:
        synth_out.close()
    in_port.close()

if __name__ == "__main__":
    main() 