# Day 01 — Instructor Guide: What is Machine Learning?

Welcome to **Day 1** of **DSAI-ML-Dec-2026-PM**!  
This folder is a standalone Day 1 teaching kit focused on building rock-solid intuition for **what Machine Learning is, why it exists, and how it thinks**—before diving into AI vs. ML vs. DL vs. GenAI (Day 2) and deeper Python labs (Days 4–5).

---

## 📂 Files in Day 1

| File | Purpose |
|---|---|
| [README.md](file:///Users/dipenparihar/Documents/CBC/DSAI/MachineLearning/dipen/Day-01/README.md) | This file — Instructor lesson plan, timing, classroom activities, and answer key. |
| [01-what-is-machine-learning.md](file:///Users/dipenparihar/Documents/CBC/DSAI/MachineLearning/dipen/Day-01/01-what-is-machine-learning.md) | Student reading & reference guide (concepts, diagrams, terminology, exercises). |
| [01-day1-classroom-demo.ipynb](file:///Users/dipenparihar/Documents/CBC/DSAI/MachineLearning/dipen/Day-01/01-day1-classroom-demo.ipynb) | Live classroom demo notebook (`if/else` breakdown vs. `LinearRegression` on `salary.csv`). |

---

## ⏱️ Suggested Session Plan (2.5 – 3 Hours)

| Time | Block | How to Teach It |
|---|---|---|
| **0:00 – 0:20** | **1. Icebreaker & Everyday ML** | Ask students: *"What apps did you open before coming to class?"* Map their answers (Instagram/TikTok feed, Google Maps, Gmail spam, Spotify, banking fraud alerts) to ML predictions. |
| **0:20 – 0:45** | **2. Traditional Programming vs. ML** | Draw the two flowcharts on the board. Run **Activity 1** (ask students to write `if/else` rules for a spam filter or recognizing a cat—watch how fast edge cases break the rules). |
| **0:45 – 1:15** | **3. Core ML Vocabulary** | Walk through a 5-row table from `salary.csv`. Introduce `Dataset`, `Row`, `Feature (X)`, `Target (y)`, `Algorithm`, `Model`, `Training`, and `Prediction`. Emphasize *Algorithm = Recipe, Model = Finished Dish*. |
| **1:15 – 1:30** | **Break** | — |
| **1:30 – 2:00** | **4. Types of ML & Regression vs. Classification** | Draw the 3-branch tree: Supervised (Regression vs. Classification), Unsupervised (Clustering), Reinforcement. Play the **"Name That Problem"** rapid-fire round with the course datasets (`houses`, `churn`, `fraud`, `tickets`, `retail`). |
| **2:00 – 2:30** | **5. Live Demo: First ML Model** | Run [01-day1-classroom-demo.ipynb](file:///Users/dipenparihar/Documents/CBC/DSAI/MachineLearning/dipen/Day-01/01-day1-classroom-demo.ipynb) on screen. Contrast brittle `if/else` rules with `model.fit(X, y)` learning from `salary.csv`. Let students pick unseen years to predict! |
| **2:30 – 2:50** | **6. Group Activity & Recap** | Pair students up for **Exercise A (Design an ML Problem)** and **Exercise B (Rules vs. ML)**. Debrief 3–4 groups, run the Quick Knowledge Check, and preview Day 2 (*AI vs ML vs DL vs GenAI*). |

---

## 🎤 Interactive Classroom Prompts (Low-Friction & High-Engagement)

### Activity 1: "The Impossible Rulebook" (10 mins)
Ask the class to invent `if/else` rules to detect **spam emails**:
- Student 1: *"Block emails containing the word `FREE`."* → Counter: *"What about `Feel free to join our team meeting`?"*
- Student 2: *"Block `FREE MONEY`."* → Counter: *"Spammers write `FR33 M0N3Y` or send an image!"*
- **Punchline:** Writing rules manually is a never-ending game of whack-a-mole. Feeding 100,000 labeled emails to an ML model lets it learn patterns across words, senders, and structure automatically.

### Activity 2: "Memorization vs. Learning" (5 mins)
Ask students: *"If I give you 10 math practice problems with answers, and you memorize 'Question 1 = 42, Question 2 = 17', what happens on the final exam?"*  
Connect directly to **Generalization**: ML isn't a lookup table—we want patterns that work on **unseen** data.

### Activity 3: "Name That ML Type" (Using Course Datasets)
Read out scenarios from `../../DSAI-ML-Dec-2026-PM/Assets/datasets/` and have students call out **Supervised (Regression / Classification)** or **Unsupervised**:
1. Predict `price_cad` of a used car (`cars.csv`) → **Supervised — Regression**
2. Predict whether a customer will cancel (`churn.csv`) → **Supervised — Classification**
3. Predict delivery time in `minutes` (`delivery.csv`) → **Supervised — Regression**
4. Route a support ticket to Billing, Network, or Password (`tickets.csv`) → **Supervised — Classification**
5. Group shoppers in `retail.csv` without any label column → **Unsupervised — Clustering**

---

## ✅ Instructor Answer Key (for Student Lesson)

### Section 9 — Quick Knowledge Check
1. **Traditional vs. ML:** Traditional programming uses human-written rules + data to produce answers. Machine Learning uses historical data + known answers to learn a model, which then predicts answers on new data.
2. **Apartment Rent Dataset:**
   - **Features (`X`):** `sqft`, `bedrooms`, `neighborhood`
   - **Target (`y`):** `rent_price`
   - **Problem Type:** **Regression** (predicting a continuous dollar amount).
3. **Email Routing (`Billing` / `Technical` / `General`):** **Supervised Learning — Classification** (multi-class classification).
4. **False:** Getting 100% on training data can mean the model **memorized** the training examples (overfitting) rather than learning general patterns, so it may still make mistakes on unseen data.
5. **When `if/else` is better:** Deterministic calculations with exact rules (e.g., tax brackets, unit conversions, payroll formulas, shipping rate tables, password length validation).

### Section 10 — Exercise B (Rules vs. ML Debate)
1. **Celsius to Fahrenheit:** **Traditional Rules** — exact mathematical formula (`F = C * 9/5 + 32`), zero ambiguity.
2. **Pneumonia from X-ray:** **Machine Learning** — impossible to write pixel-level `if/else` rules for medical imaging.
3. **13% Sales Tax:** **Traditional Rules** — legally fixed arithmetic formula (`total * 0.13`).
4. **Netflix Cancellation (Churn):** **Machine Learning** — complex human behavior patterns across watch time, logins, and engagement.

---

## 🔗 Bridge to Next Classes

- **Day 2:** [AI vs ML vs DL vs Generative AI & Project Deep Blue](../../DSAI-ML-Dec-2026-PM/Day-02/readme.md) — clarifies where ML sits inside the broader AI landscape.
- **Day 3:** [What is Machine Learning? (v2 Recap & Python Quickstart)](../../DSAI-ML-Dec-2026-PM/Day-03/01-what-is-machine-learning-v2.md) — reinforces vocabulary before hands-on labs.
- **Day 4–5:** Train/Test Split, Linear Regression, Classification, and Model Choice workbooks.

