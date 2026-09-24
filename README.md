# Fake News Detection System

Практичен дел од проектот по Интелигентни системи – детекција на лажни вести
со класични ML модели, невронска мрежа (TF-IDF) и трансформер модел (DistilBERT).

## Структура

- `train.py` – целосен pipeline за тренирање: вчитување и подготовка на податоците,
  тренирање на Naive Bayes, Logistic Regression, SVM, Random Forest, невронска мрежа
  и DistilBERT, и зачувување на сите модели во `trained_models/`.
- `app.py` – Gradio интерфејс за тестирање на моделите врз нов текст.
- `data/news.csv` – датасет користен за тренирање.
- `trained_models/` – веќе истренираните модели (не е потребно повторно тренирање
  за да се тестира апликацијата).
- `requirements.txt` – потребни Python пакети.

## Забелешка за големите модели (GitHub)

`model_neural_net.keras` (~360MB) и `trained_models/distilbert_fake_news_final/` (~267MB)
ги надминуваат лимитот на GitHub од 100MB по датотека, па се исклучени преку `.gitignore`
и не се дел од репозиториумот. Тие се хостирани посебно на: **[TODO: додади линк до Google
Drive / Hugging Face Hub]**. За да ги користиш локално, преземи ги и стави ги во
`trained_models/` пред да го стартуваш `app.py` – без нив апликацијата автоматски работи
само со класичните модели (Logistic Regression, Naive Bayes, SVM, Random Forest).

## Стартување

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Ова ќе отвори локален веб-интерфејс каде може да се избере модел
(Logistic Regression, Naive Bayes, SVM, Random Forest, Neural Network, DistilBERT)
и да се внесе текст на вест за да се добие предикција дали е лажна или вистинита.

Ако `tensorflow` или `torch`/`transformers` не се инсталирани, апликацијата автоматски
ги отфрла Neural Network и/или DistilBERT од листата и продолжува да работи само
со класичните модели.

## Повторно тренирање

```bash
python train.py
```

Ги презапишува моделите во `trained_models/` со истите хиперпараметри со кои
се добиени резултатите прикажани во извештајот.
