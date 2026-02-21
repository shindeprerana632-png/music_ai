# STEP 1: Import Libraries
import glob
import numpy as np
import music21

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from music21 import stream, note, chord


# STEP 2: Read MIDI Files and Extract Notes
notes = []

for file in glob.glob("dataset/*.mid"):
    midi = music21.converter.parse(file)

    parts = music21.instrument.partitionByInstrument(midi)
    if parts:
        elements = parts.parts[0].recurse()
    else:
        elements = midi.flat.notes

    for element in elements:
        if isinstance(element, music21.note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, music21.chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

print("Total Notes Extracted:", len(notes))


# STEP 3: Prepare Sequences
sequence_length = 100

unique_notes = sorted(set(notes))
note_to_int = {note: number for number, note in enumerate(unique_notes)}

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):
    seq_in = notes[i:i + sequence_length]
    seq_out = notes[i + sequence_length]

    network_input.append([note_to_int[n] for n in seq_in])
    network_output.append(note_to_int[seq_out])

network_input = np.reshape(
    network_input, (len(network_input), sequence_length, 1)
)
network_input = network_input / float(len(unique_notes))
network_output = np.array(network_output)


# STEP 4: Build LSTM Model
model = Sequential()

model.add(LSTM(256, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
model.add(Dropout(0.3))

model.add(LSTM(256))
model.add(Dropout(0.3))

model.add(Dense(256))
model.add(Dense(len(unique_notes), activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
model.summary()


# STEP 5: Train Model
model.fit(
    network_input,
    network_output,
    epochs=30,
    batch_size=64
)


# STEP 6: Generate Music
int_to_note = {number: note for note, number in note_to_int.items()}

start = np.random.randint(0, len(network_input)-1)
pattern = network_input[start]

generated_notes = []

for i in range(200):
    prediction_input = np.reshape(pattern, (1, len(pattern), 1))
    prediction = model.predict(prediction_input, verbose=0)

    index = np.argmax(prediction)
    generated_notes.append(int_to_note[index])

    pattern = np.append(pattern, [[index / float(len(unique_notes))]], axis=0)
    pattern = pattern[1:]


# STEP 7: Convert to MIDI
output_notes = []

for pattern in generated_notes:
    if '.' in pattern:
        notes_in_chord = pattern.split('.')
        chord_notes = [note.Note(int(n)) for n in notes_in_chord]
        output_notes.append(chord.Chord(chord_notes))
    else:
        output_notes.append(note.Note(pattern))

midi_stream = stream.Stream(output_notes)
midi_stream.write('midi', fp='generated_music.mid')

print("Music Generated: generated_music.mid")
