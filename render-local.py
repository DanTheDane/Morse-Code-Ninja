#!/usr/bin/env python3
"""
Fully local renderer for Morse Code Ninja practice sets (macOS).

No AWS account, no ebook2cw, no extra Python packages:
  * Morse tones are synthesised here (Python standard library only)
  * Spoken answers use the built-in macOS `say` command
  * MP3 encoding uses `lame`; `ffmpeg` decodes the courtesy-tone sound

It reads the same practice-set format as render.pl and assembles each item in
the same order:

    [courtesy tone] -ss- MORSE -sm- VOICE -sv- MORSE (repeat) -ss-

Example (defaults: 25 wpm, 1.6 s think pause before the answer, 0.6 s other gaps):

    ./render-local.py -i "practice-sets/Single Letter-Number - Rapid-Fire.txt"
"""

import argparse
import array
import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
import wave

RATE = 44100

MORSE = {
    'A': '.-', 'B': '-...', 'C': '-.-.', 'D': '-..', 'E': '.', 'F': '..-.',
    'G': '--.', 'H': '....', 'I': '..', 'J': '.---', 'K': '-.-', 'L': '.-..',
    'M': '--', 'N': '-.', 'O': '---', 'P': '.--.', 'Q': '--.-', 'R': '.-.',
    'S': '...', 'T': '-', 'U': '..-', 'V': '...-', 'W': '.--', 'X': '-..-',
    'Y': '-.--', 'Z': '--..',
    '0': '-----', '1': '.----', '2': '..---', '3': '...--', '4': '....-',
    '5': '.....', '6': '-....', '7': '--...', '8': '---..', '9': '----.',
    '.': '.-.-.-', ',': '--..--', '?': '..--..', '/': '-..-.', "'": '.----.',
    '=': '-...-', '+': '.-.-.', '-': '-....-', ':': '---...', ';': '-.-.-.',
    '"': '.-..-.', '(': '-.--.', ')': '-.--.-', '@': '.--.-.', '!': '-.-.--',
    '&': '.-...',
    'Å': '.--.-', 'Ä': '.-.-', 'Ö': '---.', 'Ü': '..--', 'É': '..-..',
}


# --------------------------------------------------------------------------
# Practice-set parsing (mirrors render.pl's split_on_spoken_directive)
# --------------------------------------------------------------------------

def parse_practice_set(path):
    with open(path, encoding='utf-8') as f:
        content = f.read()

    content = re.sub(r'\s—\s', ', ', content)
    content = content.replace('’', "'")
    content = re.sub(r'[ \t]+', ' ', content)
    content = re.sub(r'(?i)(mr|mrs)\.', r'\1', content)
    content = re.sub(r'!|(?<!\\);', '.', content)
    content = re.sub(r'\.\s+(?=\.)', '.', content)

    punctuation = r'((?<!\\)\.+(?!\w+\.)|(?<!\\)\?+|\^)'
    parts = re.split(punctuation, content)

    items = []
    # re.split with a capture group alternates text, delimiter, text, ...
    for i in range(0, len(parts) - 1, 2):
        raw = (parts[i] + parts[i + 1]).strip()
        if raw in ('', '^'):
            continue
        item = parse_item(raw)
        if item:
            items.append(item)
    return items


def clean_morse_text(s):
    s = re.sub(r'\|w\d+', '', s)          # per-word speed directives: not supported
    s = s.replace('^', '')
    return re.sub(r"[^A-Za-zÅÄÖÜÉåäöüé0-9.?<>/,'\s]", '', s).strip()


def clean_spoken_text(s):
    s = s.replace('^', '')
    s = re.sub(r'<[^>]+>', ' ', s)        # drop SSML tags; `say` can't use them
    s = s.replace('\\.', '.').replace('\\?', '?').replace('\\;', ';')
    return re.sub(r'\s+', ' ', s).strip()


def parse_item(raw):
    m = re.match(r'^\s*\{(.*)\}\s*\^$', raw)
    if m:
        return {'type': 'context', 'spoken': clean_spoken_text(m.group(1).replace('\\', ''))}

    if re.search(r'<courtesyTone>', raw, re.I):
        return {'type': 'tone'}

    m = re.match(r'^(.*?)[ \t]*\[(.*?)(\|(.*?))?\][ \t]*([\^.?])$', raw, re.S)
    if m:
        end = m.group(5) if m.group(5) != '^' else ''
        morse = clean_morse_text(m.group(1) + end)
        spoken = clean_spoken_text(m.group(2) + end)
        repeat = clean_morse_text((m.group(4) or '') + end)
        if repeat in ('', '.', '?'):
            repeat = morse
        return {'type': 'item', 'morse': morse, 'spoken': spoken, 'repeat': repeat}

    text = clean_morse_text(raw)
    if not text:
        return None
    return {'type': 'item', 'morse': text, 'spoken': clean_spoken_text(text), 'repeat': text}


# --------------------------------------------------------------------------
# Audio generation
# --------------------------------------------------------------------------

def silence(seconds):
    return array.array('h', bytes(2 * int(round(seconds * RATE))))


def tone(seconds, freq, amplitude, ramp=0.005):
    n = int(round(seconds * RATE))
    r = min(int(ramp * RATE), n // 2)
    out = array.array('h', bytes(2 * n))
    w = 2 * math.pi * freq / RATE
    peak = amplitude * 32767
    for i in range(n):
        env = 1.0
        if i < r:
            env = 0.5 - 0.5 * math.cos(math.pi * i / r)
        elif i >= n - r:
            env = 0.5 - 0.5 * math.cos(math.pi * (n - 1 - i) / r)
        out[i] = int(peak * env * math.sin(w * i))
    return out


class MorseSynth:
    def __init__(self, wpm, farnsworth_wpm, freq, amplitude):
        self.dit = 1.2 / wpm
        self.freq = freq
        self.amplitude = amplitude
        self.char_gap = 3 * self.dit
        self.word_gap = 7 * self.dit
        if farnsworth_wpm and farnsworth_wpm < wpm:
            # ARRL Farnsworth timing: stretch only the gaps between characters/words
            delay = (60 * wpm - 37.2 * farnsworth_wpm) / (farnsworth_wpm * wpm)
            self.char_gap = 3 * delay / 19
            self.word_gap = 7 * delay / 19
        self._dit_tone = tone(self.dit, freq, amplitude)
        self._dah_tone = tone(3 * self.dit, freq, amplitude)
        self._cache = {}

    def _char_codes(self, word):
        """Yield code strings for a word; <AR> style prosigns run letters together."""
        for m in re.finditer(r'<([^>]+)>|(.)', word):
            if m.group(1):
                code = ''.join(MORSE.get(c, '') for c in m.group(1).upper())
            else:
                code = MORSE.get(m.group(2).upper(), '')
                if not code:
                    print(f"  warning: no Morse for {m.group(2)!r}, skipped", file=sys.stderr)
            if code:
                yield code

    def render(self, text):
        if text in self._cache:
            return self._cache[text]
        out = array.array('h')
        intra = silence(self.dit)
        words = text.split()
        for wi, word in enumerate(words):
            if wi:
                out.extend(silence(self.word_gap))
            for ci, code in enumerate(self._char_codes(word)):
                if ci:
                    out.extend(silence(self.char_gap))
                for ei, el in enumerate(code):
                    if ei:
                        out.extend(intra)
                    out.extend(self._dit_tone if el == '.' else self._dah_tone)
        self._cache[text] = out
        return out


def read_wav_mono16(path):
    with wave.open(path, 'rb') as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1 and w.getframerate() == RATE, path
        return array.array('h', w.readframes(w.getnframes()))


def trim_silence(samples, threshold=300, pad=0.01):
    """Remove leading/trailing near-silence so the configured pauses are accurate."""
    start, end = 0, len(samples)
    while start < end and abs(samples[start]) < threshold:
        start += 1
    while end > start and abs(samples[end - 1]) < threshold:
        end -= 1
    p = int(pad * RATE)
    return samples[max(0, start - p):min(len(samples), end + p)]


class Voice:
    def __init__(self, voice, rate, slow_rate, cache_dir):
        self.voice, self.rate, self.slow_rate = voice, rate, slow_rate
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._mem = {}

    def render(self, text):
        if text in self._mem:
            return self._mem[text]
        # Like render.pl: short words (1-4 letters) are spoken more slowly
        rate = self.slow_rate if re.fullmatch(r'\s*[A-Za-z]{1,4}\s*', text) else self.rate
        say_cmd = ['say', '-r', str(rate), '--file-format=WAVE', f'--data-format=LEI16@{RATE}']

        if self.voice == 'system':
            # The macOS System Voice (e.g. a Siri voice) can only be used by omitting -v.
            # Which voice that is can't be queried, so don't keep it in the disk cache:
            # generate fresh each run (only once per unique text, kept in memory).
            fd, tmp = tempfile.mkstemp(suffix='.wav')
            os.close(fd)
            try:
                subprocess.run(say_cmd + ['-o', tmp, '--', text], check=True)
                samples = trim_silence(read_wav_mono16(tmp))
            finally:
                os.remove(tmp)
            self._mem[text] = samples
            return samples

        key = hashlib.sha256(f'{self.voice}|{rate}|{text}'.encode()).hexdigest()
        path = os.path.join(self.cache_dir, key + '.wav')
        if not os.path.exists(path):
            tmp = path + '.tmp.wav'
            subprocess.run(say_cmd + ['-v', self.voice, '-o', tmp, '--', text], check=True)
            os.replace(tmp, path)
        samples = trim_silence(read_wav_mono16(path))
        self._mem[text] = samples
        return samples


def load_courtesy_tone(script_dir, volume=0.5):
    path = os.path.join(script_dir, 'sounds', 'plink.mp3')
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 's16le', '-ac', '1',
                          '-ar', str(RATE), '-filter:a', f'volume={volume}', '-'],
                         check=True, stdout=subprocess.PIPE).stdout
    return array.array('h', raw)


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------

def render_speed(items, speed_spec, args, voice, plink, out_path, title):
    m = re.fullmatch(r'(\d+)(?:/(\d+))?', speed_spec)
    if not m:
        sys.exit(f'Invalid speed {speed_spec!r}; use e.g. 25 or 25/13')
    morse = MorseSynth(int(m.group(1)), int(m.group(2)) if m.group(2) else None,
                       args.pitch, args.morse_volume)

    ss, sm, sv, sc = (silence(x) for x in (args.ss, args.sm, args.sv, args.sc))

    lame = subprocess.Popen(['lame', '--quiet', '-r', '-s', '44.1', '--bitwidth', '16',
                             '--signed', '--little-endian', '-m', 'm', '-b', str(args.bitrate),
                             '--tt', title, '-', out_path], stdin=subprocess.PIPE)
    write = lambda samples: lame.stdin.write(samples.tobytes())

    first = True
    after_context = False
    total = len(items)
    for n, item in enumerate(items, 1):
        if n % 250 == 0 or n == total:
            print(f'  {speed_spec} wpm: {n}/{total}')
        if item['type'] == 'tone':
            write(plink)
            continue
        if item['type'] == 'context':
            if not first and not args.nocourtesytone:
                write(plink)
                write(ss)
            first = False
            write(voice.render(item['spoken']))
            after_context = True
            continue

        if not first and not args.nocourtesytone and not after_context:
            write(plink)
        first = False

        write(sc if after_context else ss)
        write(morse.render(item['morse']))
        if not args.nospoken and item['spoken']:
            write(sm)
            write(voice.render(item['spoken']))
        if args.norepeat:
            write(ss)
        else:
            write(sv)
            write(morse.render(item['repeat']))
            write(ss)
        after_context = False

    lame.stdin.close()
    if lame.wait() != 0:
        sys.exit('lame failed')


def main():
    p = argparse.ArgumentParser(description='Render a Morse Code Ninja practice set fully locally (macOS).')
    p.add_argument('-i', '--input', required=True, help='practice-set text file')
    p.add_argument('-o', '--output', help='output directory (default: generated-sets/ in the repo folder)')
    p.add_argument('-s', '--speeds', nargs='+', default=['25'],
                   help='speeds in WPM, e.g. -s 20 25 or Farnsworth 25/13')
    p.add_argument('--sm', type=float, default=1.6, help='silence between Morse and spoken answer (s), default 1.6')
    p.add_argument('--sv', type=float, default=0.6, help='silence between spoken answer and repeat (s), default 0.6')
    p.add_argument('--ss', type=float, default=0.6, help='silence between practice items (s), default 0.6')
    p.add_argument('--sc', type=float, default=1.0, help='silence between spoken context and Morse (s)')
    p.add_argument('-p', '--pitch', type=int, default=700, help='tone frequency in Hz (default 700)')
    p.add_argument('--norepeat', action='store_true', help='do not repeat the Morse after the answer')
    p.add_argument('--nospoken', action='store_true', help='no spoken answer')
    p.add_argument('--nocourtesytone', action='store_true', help='no courtesy tone between items')
    p.add_argument('--voice', default='system',
                   help='"system" (default) = the System Voice chosen in System Settings > '
                        'Accessibility > Spoken Content, e.g. a Siri voice; or a named '
                        'macOS voice (list with: say -v "?")')
    p.add_argument('--rate', type=int, default=180, help='speech rate, words per minute')
    p.add_argument('--slow-rate', type=int, default=130, help='speech rate for 1-4 letter words')
    p.add_argument('--morse-volume', type=float, default=0.45, help='Morse amplitude 0-1')
    p.add_argument('--bitrate', type=int, default=128, help='MP3 bitrate in kbps')
    p.add_argument('-c', '--cache', default=None, help='cache directory for spoken audio')
    args = p.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    in_path = os.path.abspath(args.input)
    base = os.path.splitext(os.path.basename(in_path))[0]
    out_dir = os.path.abspath(args.output) if args.output else os.path.join(script_dir, 'generated-sets')
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = args.cache or os.path.join(script_dir, 'cache', 'local-voice')

    items = parse_practice_set(in_path)
    print(f'Parsed {len(items)} items from {in_path}')

    voice = Voice(args.voice, args.rate, args.slow_rate, cache_dir)
    plink = load_courtesy_tone(script_dir)

    for speed in args.speeds:
        tag = speed.replace('/', '-')
        out_path = os.path.join(out_dir, f'{base}-{tag}wpm.mp3')
        print(f'Rendering {out_path}')
        render_speed(items, speed, args, voice, plink, out_path, f'{base} {speed}wpm')
        print(f'Done: {out_path}')


if __name__ == '__main__':
    main()
