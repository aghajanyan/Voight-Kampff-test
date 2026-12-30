import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tkinter as tk
from tkinter import ttk
import numpy as np
from keras.src.utils.summary_utils import bold_text
import pymorphy3
import keras
import tensorflow as tf
from functools import lru_cache
import string
import re

morph = pymorphy3.MorphAnalyzer()
drop_chars = set(string.punctuation) - {'!', '?'}
trans_table = str.maketrans({ch: ' ' for ch in drop_chars})

@lru_cache(maxsize=50000)
def lemmatize_word(word):
    if word in ('emo_pos', 'emo_neg', '!', '?'):
        return word
    return morph.parse(word)[0].normal_form

def clean_and_lemmatize(text):
    x = str(text).lower()
    x = re.sub(r'<br\s*/?>', ' ', x)
    x = re.sub(r'[:;=][-o\*]?[\)\]]+|\)+', ' emo_pos ', x)
    x = re.sub(r'[:;=][-o\*]?[\(\[]+|\(+', ' emo_neg ', x)
    x = re.sub(r'([!?])', r' \1 ', x)
    x = x.translate(trans_table)
    return ' '.join(lemmatize_word(w) for w in x.split())

def on_click():
    model = keras.models.load_model("NN-3 (acc. 0.66).keras")

    firstanswer = "Вроде там нет моей проблемы. Можно мне оператора?"

    firstanswer = clean_and_lemmatize(firstanswer)
    logits = model.predict(tf.constant([firstanswer]))
    probs = tf.nn.softmax(logits, axis=-1).numpy()

    neg1 = probs[0, 0]
    neu1 = probs[0, 1]
    pos1 = probs[0, 2]

    secondanswer = clean_and_lemmatize(textbox.get("1.0", "end-1c"))

    logits = model.predict(tf.constant([secondanswer]))
    probs = tf.nn.softmax(logits, axis=-1).numpy()

    neg2 = probs[0, 0]
    neu2 = probs[0, 1]
    pos2 = probs[0, 2]

    emo1 = pos1 - neg1
    emo2 = pos2 - neg2

    if neu1 - neu2 > 0.2:
        if (emo2 < 0) and (emo1 > 0):   #явное смещение в пользу негативности
            result.config(text="Пользователь человек!", fg='green')

        if neg2 > neg1:
            if abs(emo1 - emo2) < 0.1:  #небольшое смещение в сторону негативности
                result.config(text="Установить природу пользователя затруднительно!", fg='orange')
            else:
                result.config(text="Пользователь человек!", fg='green')

        if (emo2 > emo1) and (emo2 > 0):   #смещение в сторону позитивности
            result.config(text="Пользователь ИИ-агент!", fg="red")
    else:
        result.config(text="Пользователь ИИ-агент!", fg="red")



root = tk.Tk()
root.title("Voight-Kampff test v1.0")
root.geometry("700x400")
root.resizable(False, False)


# структура с основными элементами
mainframe = tk.Frame(root)
mainframe.pack(side="left", fill="both", expand=True, padx=40, pady=10)

# ОСНОВНЫЕ ЭЛЕМЕНТЫ (начало) ===
description = tk.Label(mainframe, text="Тест Войта-Кампфа - эмпатический тест, \n"
                                       "используемый для отличия человека от репликанта. (Ф. Дик)", font=("Arial", 10))
description.pack(pady=(0, 20))

plot = tk.Label(mainframe, text="Сценарий: обращение в техническую поддержку.", font=("Arial", 10))
plot.pack(pady=(0, 10))

User_q1 = tk.Label(mainframe, text="Пользователь: Здравствуйте. У меня возникла следующая проблема [ОПИСЫВАЕТ ПРОБЛЕМУ]", font=("Arial", 10), wraplength=600, justify="left")
User_q1.pack(anchor="w", padx=12)

AnnoyingAI_a1 = tk.Label(mainframe, text="ИИ-помощник: Здравсвуйте, пользователь! Я лучший ИИ-ассистент и призван вам "
                                         "помочь с любой возникшей проблемой. Ознакомились ли вы с FAQ? [ВЫДАЕТ СПИСОК]", font=("Arial", 10), wraplength=600, justify="left")
AnnoyingAI_a1.pack(anchor="w", padx=12)

User_q2 = tk.Label(mainframe, text="Пользователь: Вроде там нет моей проблемы. Можно мне оператора?", font=("Arial", 10), wraplength=600, justify="left")
User_q2.pack(anchor="w", padx=12)

AnnoyingAI_a2 = tk.Label(mainframe, text="ИИ-помощник: Ваша проблема похожа на категорию [тема проблемы] из FAQ. Вы точно уверены,"
                                         "что там нет решения? Так можно значительно быстрее решить вашу проблему! "
                                         "Увы, но операторы в настоящий момент загружены.", font=("Arial", 10), wraplength=600, justify="left")
AnnoyingAI_a2.pack(anchor="w", padx=12)

input_block = tk.Frame(mainframe)
input_block.pack(padx=12, pady=10, fill="x")
input_block.columnconfigure(1, weight=1)

User_q3 = tk.Label(input_block, text="Пользователь:", font=("Arial", 10))
User_q3.grid(row=0, column=0, sticky="ne", padx=(0, 8), pady=2)

textbox = tk.Text(input_block, height=4, width=40, font=("Arial", 10), wrap="word", relief="solid", borderwidth=1)
textbox.grid(row=0, column=1, sticky="ew")

send_button = tk.Button(input_block, text="Отправить", font=("Arial", 10), width=14, command=on_click)
send_button.grid(row=1, column=1, sticky="e", pady=(10, 0))

result = tk.Label(mainframe, text="", fg='green', font=("Arial", 12, "bold"))
result.pack()

root.mainloop()