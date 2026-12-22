import math
import threading
import numpy as np
import sounddevice as sd
from pynput import keyboard

SAMPLE_RATE = 44100
EDO = 22
ROOT_HZ = 220.0  # Step 0 = A3 (220 Hz); Step +22 = A4 (440 Hz)
MAX_VOICES = 12

MIN_OCTAVE = -3  # -66 steps
MAX_OCTAVE = 3   # +66 steps

ROWS = [
    list("1234567890"),
    list("qwertyuiop"),
    list("asdfghjkl;"),
]

KEY_TO_BASE_STEP = {}
for r, row in enumerate(ROWS):
    row_offset = (1 - r) * 10  # top: +10, middle: 0, bottom: -10
    for c, ch in enumerate(row):
        KEY_TO_BASE_STEP[ch] = row_offset + c


class Voice:
    def __init__(self):
        self.active = False
        self.key = None
        self.step = 0
        self.phase = 0.0
        self.env = 0.0

class Edo22Synth:
    def __init__(self):
        self.lock = threading.Lock()
        self.voices = [Voice() for _ in range(MAX_VOICES)]
        self.active_key_to_voice = {}
        self.octave = 0
        self.shift_held = {"left": False, "right": False}

    def _current_octave_offset(self) -> int:
        # Left Shift overrides to -1 octave; Right Shift to +1 octave; both cancel to 0
        return self.octave * EDO
            

    @staticmethod
    def step_to_freq(step: int) -> float:
        return ROOT_HZ * (2.0 ** (step / EDO))

    def note_on(self, ch: str):
        if ch not in KEY_TO_BASE_STEP:
            return
        
        with self.lock:
            if ch in self.active_key_to_voice:
                
                return  # Ignore OS key-repeat while held
            
            voice = self._allocate_voice()
            voice.active = True
            voice.key = ch
            voice.step = KEY_TO_BASE_STEP[ch] + self._current_octave_offset()
            voice.env = 1.0
            self.active_key_to_voice[ch] = voice

    def note_off(self, ch: str):
        with self.lock:
            voice = self.active_key_to_voice.pop(ch, None)
            
            if voice is not None:
                
                voice.active = False
                voice.key = None

    def shift_press(self, side: str):
        
        delta = -1 if side == "left" else 1
        with self.lock:
            
            if self.shift_held[side]:
                return  # Ignore auto-repeat while Shift is held
            
            self.shift_held[side] = True
            self.octave = max(MIN_OCTAVE, min(MAX_OCTAVE, self.octave + delta))
            print(f"\rOctave shift: {self.octave:+d} ({self.octave * EDO:+d} steps)   ", end="", flush=True)

    def shift_release(self, side: str):
        
        with self.lock:
            
            self.shift_held[side] = False

    def _allocate_voice(self) -> Voice:
        for v in self.voices:
            if not v.active:
                return v
        # Voice stealing: reuse oldest/quietest active voice
        victim = self.voices[0]
        if victim.key in self.active_key_to_voice:
            del self.active_key_to_voice[victim.key]
        return victim

    def audio_callback(self, outdata, frames, time_info, status):
        out = np.zeros(frames, dtype=np.float32)
        t_idx = np.arange(frames, dtype=np.float32)

        with self.lock:
            for v in self.voices:
                if not v.active and v.env <= 1e-4:
                    continue

                freq = self.step_to_freq(v.step)
                phase_inc = (freq / SAMPLE_RATE)
                phases = (v.phase + phase_inc * t_idx) % 1.0
                v.phase = float((v.phase + phase_inc * frames) % 1.0)

                # Warm triangle-ish blend (fundamental + soft 2nd harmonic)
                wave = (
                    0.8 * (2.0 * np.abs(2.0 * phases - 1.0) - 1.0)
                    + 0.2 * np.sin(2.0 * np.pi * phases)
                )

                target_env = 1.0 if v.active else 0.0
                rate = 0.015 if v.active else 0.004
                envs = v.env + (target_env - v.env) * (1.0 - (1.0 - rate) ** (t_idx + 1))
                v.env = float(envs[-1])

                out += wave * envs * 0.14

        np.clip(out, -0.95, 0.95, out=out)
        outdata[:, 0] = out


def normalize_char(key) -> str | None:
    if isinstance(key, keyboard.KeyCode) and key.char:
        ch = key.char.lower()
        # Handle shifted punctuation/symbols back to unshifted 3x10 keys
        
        shifted_map = {
            "!": "1", "@": "2", "#": "3", "$": "4", "%": "5",
            "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
            ":": ";",
        }
        
        return shifted_map.get(ch, ch)
    
    return None


def main():
    synth = Edo22Synth()
    stop_event = threading.Event()

    def on_press(key):
        if key == keyboard.Key.shift_l:
            synth.shift_press("left")
            return
        
        if key in (keyboard.Key.shift_r, keyboard.Key.shift):
            synth.shift_press("right")
            
        if key == keyboard.Key.esc:
            stop_event.set()
            return False

        ch = normalize_char(key)
        
        if ch:
            synth.note_on(ch)

    def on_release(key):
        if key == keyboard.Key.shift_l:
            synth.shift_release("left")
            return
        
        if key in (keyboard.Key.shift_r, keyboard.Key.shift):
            synth.shift_release("right")
            return
        
        ch = normalize_char(key)
        
        if ch:
            synth.note_off(ch)

    stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=256,
        callback=synth.audio_callback,
    )

    print("22-EDO keyboard synth running. Left Shift = -1 oct, Right Shift = +1 oct, Esc = quit.")
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    with stream, listener:
        stop_event.wait()


if __name__ == "__main__":
    main()