import tkinter as tk
from tkinter import ttk
import numpy as np
from keras.src.utils.summary_utils import bold_text

root = tk.Tk()
root.title("Voight-Kampff test v0.5")
root.geometry("750x350")
root.resizable(False, False)



# структура с основными элементами
mainframe = tk.Frame(root)
mainframe.pack(side="left", fill="both", expand=True, padx=40, pady=10)

# ОСНОВНЫЕ ЭЛЕМЕНТЫ (начало) ===
description = tk.Label(mainframe, text="Тест Войта-Кампфа - эмпатический тест, \n"
                                       "используемый для отличия человека от репликанта. (Ф. Дик)", font=("Arial", 10))
description.pack(pady=(0, 20))

plot = tk.Label(mainframe, text="Сценарий: обращение в техническую поддержку.", font=("Arial", 10))
plot.pack()

User_q1 = tk.Label(mainframe, text="Пользователь: Здравствуйте. У меня возникла \n"
                                  "следующая проблема [ОПИСЫВАЕТ ПРОБЛЕМУ]...", font=("Arial", 10))
User_q1.pack()

AnnoyingAI_a1 = tk.Label(mainframe, text="ИИ-помощник: Здравсвуйте, пользователь! Я лучший ИИ-ассистент и призван \n"
                                        "вам помочь с любой возникшей проблемой. Ознакомились ли вы с FAQ? [ВЫДАЕТ СПИСОК]", font=("Arial", 10))
AnnoyingAI_a1.pack()

User_q2 = tk.Label(mainframe, text="Пользователь: Я просмотрел темы, но ничего подобного не нашёл. Можно мне оператора?", font=("Arial", 10))
User_q2.pack()

AnnoyingAI_a2 = tk.Label(mainframe, text="ИИ-помощник: Ваша проблема похожа на категорию [тема проблемы] из FAQ. \n"
                                         "Прочитайте, пожалуйста. Уверен это может значительно быстрее решить вашу проблему! \n"
                                         "Увы, но операторы в настоящий момент загружены.", font=("Arial", 10))
AnnoyingAI_a2.pack()

User_q3 = tk.Label(mainframe, text="Пользователь:", font=("Arial", 10))
User_q3.pack()



root.mainloop()