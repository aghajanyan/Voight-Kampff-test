import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import string
import re
import os
from functools import lru_cache
import pymorphy3
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from dask.array import positive
from sklearn.model_selection import train_test_split

import keras
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import losses

import joblib

def custom_standardization(input_data):
  lowercase = tf.strings.lower(input_data)
  stripped_html = tf.strings.regex_replace(lowercase, '<br />', ' ')
  return tf.strings.regex_replace(stripped_html,
                                  '[%s]' % re.escape(string.punctuation),
                                  '')

def custom_standardization2(input_data):
    x = tf.strings.lower(input_data)
    x = tf.strings.regex_replace(x, r'<br\s*/?>', ' ')

    # Текстовые смайлы заменяем на отдельные слова-токены
    x = tf.strings.regex_replace(x, r'[:;=][-o\*]?[\)\]]+|\)+', ' emo_pos ')
    x = tf.strings.regex_replace(x, r'[:;=][-o\*]?[\(\[]+|\(+', ' emo_neg ')

    # Отделяем восклицательный и вопросительный знаки пробелами
    x = tf.strings.regex_replace(x, r'([!?])', r' \1 ')

    # Остальную пунктуацию (точки, запятые, кавычки) убираем
    drop_punct = string.punctuation.replace('!', '').replace('?', '')
    x = tf.strings.regex_replace(x, r'[%s]' % re.escape(drop_punct), ' ')

    # Схлопываем лишние пробелы
    return tf.strings.strip(tf.strings.regex_replace(x, r'\s+', ' '))

morph = pymorphy3.MorphAnalyzer()

@lru_cache(maxsize=50000)
def lemmatize_word(word):
    if word in ('emo_pos', 'emo_neg', '!', '?'):
        return word
    return morph.parse(word)[0].normal_form

drop_chars = set(string.punctuation) - {'!', '?'}
trans_table = str.maketrans({ch: ' ' for ch in drop_chars})

def clean_and_lemmatize(text):
    x = str(text).lower()
    x = re.sub(r'<br\s*/?>', ' ', x)
    x = re.sub(r'[:;=][-o\*]?[\)\]]+|\)+', ' emo_pos ', x)
    x = re.sub(r'[:;=][-o\*]?[\(\[]+|\(+', ' emo_neg ', x)
    x = re.sub(r'([!?])', r' \1 ', x)
    x = x.translate(trans_table)
    return ' '.join(lemmatize_word(w) for w in x.split())

data = pd.read_csv("rusentitweet_full.csv")

example = data['text']
symb = '@'
result = []

for i in range(len(example)):
    result.append(" ".join(word for word in example[i].split() if not word.startswith(symb)))

data['text'] = pd.DataFrame(result, columns=['text'])

#lables = ['skip', 'negative', 'neutral', 'positive', 'speech']

# разметка классов в числовом виде
labels5 = {
    'skip': 0,
    'negative': 1,
    'neutral': 2,
    'positive': 3,
    'speech': 4,
}

# разметка 3-х классов в числовом виде
labels3 = {
    'negative': 0,
    'neutral': 1,
    'positive': 2,
}

number = 0
for k in labels5:
    data.loc[data['label'] == k, 'label'] = number
    number += 1

# 3-х классовый вариант (оставляем поз, нег и нейт)
data = data[(data['label'] == 1) | (data['label'] == 2) | (data['label'] == 3)]

# перевод в lables3 через -1
for i in range(len(data)):
    data.loc[data.index[i], 'label'] -= 1

# Лемматизация
data['text'] = data['text'].apply(clean_and_lemmatize)


# разбиение датасета на входные признаки и выходной результат (риск социального конфликта)
datasetin = data['text'].astype(str).to_numpy()
datasetout = data['label'].astype(int).to_numpy()

maxlen = len(datasetin[0].split())
for i in range(len(datasetin)):
    if maxlen < len(datasetin[i].split()):
        maxlen = len(datasetin[i].split())


# разбиение на обучающую и тестовую выборку
trainin, testin, trainout, testout = train_test_split(datasetin, datasetout, test_size=0.2, random_state=42)

max_features = 10000
sequence_length = 70

vectorize_layer = layers.TextVectorization(
    standardize=None,
    max_tokens=max_features,
    output_mode='int',
    output_sequence_length=sequence_length)

vectorize_layer.adapt(trainin)

embedding = 15
model = tf.keras.Sequential([
    vectorize_layer,
    layers.Embedding(
        input_dim=vectorize_layer.vocabulary_size(),
        output_dim=embedding,
        embeddings_regularizer=keras.regularizers.l2(1e-4)
    ),
  layers.Dropout(0.4),
  layers.Bidirectional(layers.LSTM(24)),
  layers.Dropout(0.4),
  layers.Dense(3)])

model.compile(
    loss=losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer='adam',
    metrics=['accuracy']
)

history = model.fit(trainin, trainout, epochs=5, batch_size=64, validation_data=(testin, testout))

results = model.evaluate(testin, testout, return_dict=True)

plt.plot(history.history['accuracy'], label='Traning accuracy')
plt.plot(history.history['val_accuracy'], label='Testing accuracy')
plt.title("Learning process")
plt.xlabel("Epoch")
plt.ylabel("Error")
plt.show()

print("Loss:", results['loss'])
print("Accuracy:", results['accuracy'])

# сохранение модели
model.save(f"NN-3 (acc. {results['accuracy']:.2f}).keras")

print('done')
