import time
import fluidsynth

fs = fluidsynth.Synth(gain=0.8)
fs.start()  # Se não sair som, teste fs.start(driver="pipewire") ou "pulseaudio" / "dsound"

sfid = fs.sfload("FluidR3_GM.sf2")
fs.program_select(0, sfid, 0, 0)

# Toca um acorde de Dó maior (MIDI 60, 64, 67)
for nota in [60, 64, 67]:
    fs.noteon(0, nota, 100)

time.sleep(1.5)

for nota in [60, 64, 67]:
    fs.noteoff(0, nota)

fs.delete()