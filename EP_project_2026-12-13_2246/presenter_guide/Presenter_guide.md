---
title: "Presenter’s guide: deep learning for ectopic pregnancy prediction"
author: "Sameer Khaliqi"
date: "13 December 2026"
---

## How to use this guide

Read "The basic ideas" and "The models" once before the talk. They explain every term on the slides in plain words, with no maths needed.

Then use "Slide by slide" as your script: for each slide it says what is on screen and what to say, in about one minute. The examiner questions and the glossary are for revision on the day.

## The basic ideas

Every model in this talk does one job. It reads four facts from a woman's first visit and gives her chance of an ectopic pregnancy (EP), a number from 0% to 100%.

### What a prediction model is

- **Inputs:** the four first-visit facts: risk factor (yes or no), symptoms, the first transvaginal ultrasound finding, and the hCG category.
- **Output:** a risk, for example 2% or 85%.
- **Learning:** the model learns the link between the facts and the outcome from past women whose outcome is known.

### Training and testing

- **Development set:** 1,996 Brazilian women (170 with EP). The models learn and are tuned on these women only.
- **Test set:** 499 other women (42 with EP), hidden until the end and used once. It is an exam the model has never seen, so the score is honest.
- **Cross-validation:** to compare settings, the development women were split into 3 parts. A model trained on 2 parts and was scored on the third, three times over.
- **Early stopping:** one pass through the training data is an *epoch*. Training stopped when the score on held-back women had not improved for 15 epochs, before the network began to memorise.

### AUROC: does the model put the right women at the top?

Pick one woman with EP and one without, at random. AUROC is the chance that the model gives the woman with EP the higher risk.

- 0.5 means a coin toss and 1.0 means perfect.
- Logistic regression scored 0.9925: in about 99 of 100 such pairs, it ranked the two women correctly.
- The name means Area Under the Receiver Operating Characteristic curve. The ROC curve plots the share of EPs caught (sensitivity) against the share of false alarms as the alarm threshold moves from high to low. AUROC is the area under that curve.
- AUROC looks only at the order of the women, not at whether the percentages are right. That is why calibration is checked too.
- **Inconclusive-scan AUROC** is the same measure computed only on the 107 test women (11 with EP) whose first scan was normal or showed only free fluid or a mass. These are the women doctors are unsure about, so a model could help most here.

### Calibration: are the percentages honest?

If a model says 20% for 100 women, about 20 of them should have an EP.

- **Calibration slope:** 1 is ideal. Below 1, the risks are too extreme (overconfident): high risks are too high and low risks too low. Above 1, they are too timid.
- Logistic regression had a slope of 1.16 (slightly timid). The deep models had 0.70 to 0.77 (overconfident).
- **Observed/expected (O/E):** the real number of EPs divided by the number the model predicted (the sum of its risks). 1 is ideal; above 1 means the model underestimates risk. At a 15% EP rate, O/E was 1.04 to 1.17, so the models predicted 4% to 17% too few EPs.

### Log-loss: the score the networks learn from

For each woman, take the probability the model gave to what really happened, and take minus its natural logarithm. Average this over all women. Lower is better, and 0 is perfect.

$$
\text{log-loss} = -\frac{1}{N}\sum_{i=1}^{N}\Big[\,y_i \ln p_i + (1-y_i)\ln(1-p_i)\,\Big]
$$

Here N is the number of women, y is 1 if she had an EP and 0 if not, and p is the risk the model gave her.

| What happened | The model said | Her log-loss |
| --- | --- | --- |
| EP | 90% | 0.11 |
| EP | 50% | 0.69 |
| EP | 10% | 2.30 |
| EP | 1% | 4.61 |
| No EP | 2% | 0.02 |
| No EP | 90% | 2.30 |

Why it is used:

1. **The networks learn from it.** Training nudges the weights, batch by batch, to lower the log-loss (also called binary cross-entropy). AUROC cannot be used for this, because it changes only when two women swap places, so it gives no smooth signal to follow.
2. **It rewards honest percentages, not just the right order.** The lowest possible log-loss comes from giving each woman her true risk.
3. **It punishes confident mistakes hard.** Saying 1% to a woman who has an EP costs 4.61, over 40 times the 0.11 for saying 90%.
4. **In this study** it chose when to stop training (early stopping) and which setting won the tuning (3-fold cross-validated log-loss).

For scale, a model that ignores the patient and says 8.5% to everyone scores 0.29. The tuned MLP scored 0.061.

### The four measures at a glance

| Measure | Question it answers | Best value | Bad sign |
| --- | --- | --- | --- |
| AUROC | Does it rank women with EP above women without? | 1.0 | Near 0.5 (coin toss) |
| Calibration slope | Are the risks too extreme or too timid? | 1.0 | Below 1: overconfident |
| Observed/expected | Does it predict the right number of EPs? | 1.0 | Above 1: underestimates risk |
| Log-loss | How good are the percentages overall? | 0 | Near 0.29 here (no better than guessing the average) |

## The models

All the models read the same four facts and give a risk. They differ only in how they combine the facts, from a simple points score to networks with hundreds of thousands of learned numbers.

### How a neural network learns

- A network is a stack of layers of simple units. Each unit multiplies its inputs by **weights**, adds them up and passes the total through a simple bend (the activation function). The weights are the network's **parameters**.
- Training starts from random weights. The network sees a batch of women, its log-loss is measured, and every weight is nudged slightly in the direction that lowers it. The nudging rule used here is called **AdamW**.
- A category such as "pain and bleeding" is turned into a short list of learned numbers, an **embedding**, so the network can do arithmetic with it.
- **Dropout** switches off a random share of units during training, so the network cannot lean on any one unit and memorise the training women.

### The three classic comparators

- **Logistic regression (LR).** Gives each fact a weight, like points on a score sheet, adds the points, and turns the total into a risk with an S-shaped curve. It treats each fact separately unless a combination is added by hand. It is the standard method for medical prediction, so a new model must beat it to be worth using.
- **Gradient boosting.** Builds hundreds of small decision trees in a row, each one correcting the mistakes of the trees before it. It finds combinations of facts by itself.
- **Lookup table.** For each combination of the four facts, the share of past women with that combination who had an EP. A rare combination borrows from a simpler grouping.

### The five deep learning architectures

- **MLP (multilayer perceptron).** The basic neural network: the embedded facts pass through layers in which every unit connects to every unit of the next layer. The tuned MLP had 2 layers of 32 units and 1,409 weights. It tied logistic regression (AUROC 0.9926 against 0.9925).
- **ResNet (residual network).** An MLP built from blocks, where each block adds a small correction to its input through a shortcut that skips the block. Shortcuts let very deep networks train, and *batch normalisation* keeps the numbers in a steady range. Here it had 134,977 weights, was the least stable across random starts, and was significantly worse than logistic regression.
- **DCN-V2 (Deep & Cross Network, version 2).** Two parts side by side: cross layers that multiply facts together explicitly (for example symptoms × scan finding) and an ordinary deep tower. Google built it to rank adverts. It scored best on inconclusive scans (0.917), but with only 11 EPs in that group no ranking there is reliable.
- **FT-Transformer (Feature Tokenizer + Transformer).** Each fact becomes a *token*, a vector like a word in a sentence. *Self-attention*, the mechanism behind chatbots, lets each fact look at every other fact and weigh what matters together. It was the largest model (334,978 weights) and the weakest on inconclusive scans (0.823).
- **TabNet.** A Google network for tables that works in steps. At each step an attention mask picks a few facts to look at (its *sparsemax* can give a fact exactly zero weight), so you can see which facts it used. It was written from scratch for this project, was the most sensitive to its settings, and was significantly worse than logistic regression.

### Tuning

- Settings that people choose rather than the network learning them (number of layers, width, dropout, learning rate, batch size) are called **hyperparameters**.
- **Random search:** each architecture tried its published default plus 12 random settings. Each was scored by 3-fold cross-validated log-loss on the development women, and the lowest won.
- The winner was retrained on all 1,996 development women from three random starting points (**seeds**), to see how stable it is.
- Tuning lowered the cross-validated log-loss for four architectures but did not raise test AUROC by more than 0.001. With only 170 EPs to learn from, the search partly fitted noise.

### Recalibration (Step B)

Recalibration keeps the model's order of women and fixes only its percentages.

- The model's output is written as log-odds (the **logit**: 50% is 0, 8.5% is −2.4, 99% is +4.6). Two numbers fitted on local records correct it: new logit = a + b × old logit.
- **a** moves every risk up or down, which fixes observed/expected. **b** stretches or squeezes the risks, which fixes the calibration slope.
- It is like correcting a thermometer that reads two degrees low: the order of hot and cold days was already right.
- About 500 local records were needed. With 50 to 200, a and b are so noisy that recalibration can make the model worse.

### Transfer learning (Step C)

- Keep the whole trained Phase 1 network: it already knows how the four first-visit facts relate to EP.
- Attach a small new branch for the eight Kabul history variables: embeddings, one layer of 32 units and one output. Its output is added to the Phase 1 network's logit.
- The branch's last layer starts at zero, so training starts exactly at the Phase 1 model and can only move on from there.
- Fine-tune on local records: the old network moves slowly (one tenth of its tuned learning rate) and the new branch learns faster (learning rate 0.001).
- **From scratch**, the alternative, trains the same architecture from random weights on the local records only.
- In plain words: an experienced doctor who moves to a new hospital learns its local patterns faster than a new graduate. At 1,200 local records, transfer won for all five architectures.

## Slide by slide

The deck has 25 slides. For each one: what is on screen, what to say, and how many clicks it needs. A click (arrow key) builds the figure one step at a time. Each slide also carries fuller speaker notes.

1. **Title.** A gestational sac drawn as a network. Say who you are and the question: can deep learning predict ectopic pregnancy at the first visit, and help Afghan hospitals? Give the plan: medicine, study, results, demo, conclusions.
2. **A normal pregnancy implants inside the uterus** (4 clicks). A textbook illustration of the uterus, tubes and ovaries.
    - Each click adds a step and its number on the drawing: egg released, fertilisation in the tube, the dashed route, implantation (circled).
    - Say that implantation happens 8–10 days after ovulation, and the embryo then grows inside a fluid-filled gestational sac.
3. **On ultrasound, a pregnancy in the uterus shows a sac** (3 clicks). A real scan at about 5 weeks.
    - Click 1 rings the gestational sac: fluid looks black, so the sac is a dark circle. Click 2: the yolk sac. Click 3: the 3 mm embryo.
    - Say the timeline: sac at 4.5–5 weeks, yolk sac at 5–5.5, embryo and heartbeat at about 6. A sac with a yolk sac in the uterus confirms the pregnancy is there.
4. **An ectopic pregnancy implants outside the uterus** (3 clicks). The same illustration, showing ectopic sites.
    - Click 1 rings the tube: about 97% are there. Click 2 rings the rare sites. Click 3 shows bleeding: the tube cannot stretch and can burst.
    - Say that damaged tubes raise the risk; that is the risk-factor input of the models.
5. **Ectopic pregnancy is often missed, and it can kill.** Three numbers and a band. Say: 1–2% of pregnancies; the leading cause of maternal death in the first trimester; 6–16% of pregnant women seen in emergency with pain or bleeding; up to half not recognised at the first visit.
6. **At the first visit, doctors have four clues.** Say these four clues are exactly the inputs of every model. An inconclusive scan means repeat tests over several days, which is hard for many Afghan women.
7. **One in four first scans is inconclusive** (1 click). Three real scans, with bars from all 2,495 Brazilian women.
    - Say: sac in the uterus, 0% had EP; signs outside the uterus, 93–100%; no sac seen, 3% to 78%.
    - Click: 617 women (25%) had an inconclusive scan, and 65 had EP. This is where a model can help most.
8. **Can deep learning predict ectopic pregnancy…?** Phase 1 on real Brazilian data; Phase 2 simulated with steps A, B and C. Say why Afghanistan: 521 maternal deaths per 100,000 live births in 2023.
9. **2,495 women seen at a Brazilian emergency unit.** Say 212 had EP; 1,996 women for development and 499 kept for the test; 107 test women had an inconclusive scan.
10. **I compared five deep learning architectures.** A sketch of each network. Give one sentence per model (see "The models"), then the tuning: default plus 12 random settings, scored by cross-validated log-loss.
11. **Networks learn by lowering the log-loss** (2 clicks). Two curves, one for women with EP and one without.
    - Click 1: a woman with EP given 90% costs 0.11. Click 2: given 10%, she costs 2.30.
    - Say its three uses: training, early stopping and tuning. Guessing 8.5% for everyone scores 0.29; the tuned MLP scored 0.061.
12. **Good models rank well and give honest percentages** (2 clicks).
    - Left: the real ROC curve of logistic regression on the 499 test women, AUROC 0.9925. Give the pair definition. Click 1: on inconclusive scans the curve sags to 0.909.
    - Right: calibration; the diagonal is honest. Click 2: a deep model that says 90% is right about 84% of the time.
13. **No deep model beat logistic regression.** Dots with 95% intervals. Say the MLP tied logistic regression (0.9926 against 0.9925), while ResNet and TabNet were significantly worse. With 168 possible patients there is little left to find.
14. **Deep models were overconfident, and tuning did not help.** Say inconclusive-scan AUROC was 0.82–0.92, with too few EPs to rank models. Deep models had slopes of 0.70–0.77, and tuning moved test AUROC by under 0.001 at best.
15. **No Afghan records yet, so I built a synthetic cohort.** Say how each synthetic woman is built and that her true risk is known. 8.5% is the real Brazilian rate; 15% is assumed.
16. **Step A.** Say the ranking stays good, but at 15% EP every model predicts 4–17% too few cases (observed/expected 1.04–1.17).
17. **Step B.** The calibration slope against the number of local records. Say the band narrows as records grow; about 500 are needed, and with 50 recalibration can make things worse.
18. **Step C: transfer learning reuses the Phase 1 network** (2 clicks). Click 1 adds the history branch, which starts at zero. Click 2 compares transfer with training from scratch. Use the doctor analogy.
19. **Step C: transfer beat training from scratch.** Open circles are from scratch, filled ones transfer. Say transfer won for all five, by up to 0.0245 (TabNet), and the Kabul history adds at most 0.004 on inconclusive scans.
20. **Live demo.** Open EP_live_demo.html (it works offline) and follow the order in the speaker notes: clear ectopic, intrauterine, inconclusive with and without a risk factor, a patient from the audience, then the Phase 2 section and Step B with 50 and 500 records.
21. **Limitations.** Say: Phase 2 is simulated; one hospital; few events; late Kabul controls; a preprint; coarse inputs. No Afghan patients were studied.
22. **Conclusion.** Read the statement, then one line for Phase 1 and each step.
23. **Next steps.** 500 records with ethics approval; recalibrate, then transfer; richer inputs; validate before any clinical use.
24. **Questions?** Use the examiner questions below.
25. **Sources and figure credits.** Point out that the illustrations and scans are freely licensed images from Wikimedia Commons, credited here.

## Questions examiners may ask

Short answers you can give in one breath. Each rests on a number in the paper.

- **Why did deep learning not beat logistic regression?** With four categorical inputs there are only 2 × 4 × 7 × 3 = 168 possible patients, and logistic regression already captures nearly all the signal. Deep learning needs many inputs and much data; here it had 170 EPs to learn from. Reviews and benchmarks find the same (Christodoulou 2019; Grinsztajn 2022).
- **Why are the AUROCs so high, near 0.99?** In the Brazilian dataset, a sac or heartbeat seen outside the uterus also counted as proof of the diagnosis, so those women are easy to rank. That inflates every model's AUROC. The honest test is the inconclusive-scan group, where AUROC was 0.82 to 0.92.
- **Why tune on log-loss and not on AUROC?** Log-loss scores the percentages themselves and changes smoothly, so a network can learn from it. AUROC only checks the order of the women and changes in jumps.
- **Why did tuning not help?** With 170 EPs, the differences between settings were smaller than the noise. The search partly picked settings that were lucky on the development women.
- **What does "significantly worse" mean?** The test women were resampled 1,000 times (paired bootstrap). For ResNet and TabNet, the 95% interval of their AUROC difference from logistic regression stayed below zero.
- **Why synthetic data, and what did it bring?** Afghan records are not yet available, so it let Phase 2 be built and rehearsed now. Each synthetic woman's true risk is known, so every model can be measured against the best possible. It gave two planning answers: about 500 local records to recalibrate, and transfer learning over training from scratch.
- **How was the synthetic data made?** Each synthetic woman joins two blocks through her outcome. Her first-visit findings are copied from a held-out Brazilian woman with the same outcome. Her history comes from a generator that reproduces all 24 published Kabul figures within their 95% intervals.
- **Why do the synthetic Afghan women have Brazilian symptoms and scans?** No Afghan first-visit data are published; the Kabul study reports only history. So the findings are borrowed, assuming that women with the same outcome show similar symptoms and scans. This is the main assumption real Afghan data must test.
- **Where do 8.5% and 15% come from?** 8.5% is the real EP rate in the Brazilian data (212 of 2,495). 15% is an assumed setting where women arrive later and sicker; it was not measured anywhere.
- **Is any of this evidence about Afghan patients?** No. Phase 2 shows how the methods behave and how much local data they need. Every number must be checked on real Afghan records.
- **Are the models in the demo real?** Yes. The page holds every trained weight from the Colab run, computes each prediction in the browser and reproduces the test results to four decimals.
- **Can the demo take Afghan data?** Yes: it has the synthetic Afghan cohorts built in and reads any CSV with the same columns. Real records have no known true risk, so they would be judged against their real outcomes.
- **Why did transfer learning help?** The Phase 1 network already knows how the first-visit facts relate to EP, so with 1,200 records it only has to adjust. It helped most for TabNet and ResNet, the hardest to train on little data.
- **What are the Kabul study's weaknesses?** It is a preprint, not yet peer reviewed. Four printed counts conflicted with its own percentages and were corrected. Its controls were women at 28 weeks of pregnancy or more, not women seen early.
- **What would make the model useful in clinics?** Richer inputs (exact hCG values and their change over 48 hours, ultrasound detail, symptom timing), validation on Afghan patients and ethics approval. It would flag women for close follow-up, not make the diagnosis.

## Glossary

| Term | Meaning |
| --- | --- |
| AdamW | The rule that nudges a network's weights during training. |
| Adnexal mass | A lump beside the uterus, in the tube or ovary area. On a first scan it can be a tubal ectopic pregnancy. |
| AUROC | The chance that a model gives a random woman with EP a higher risk than a random woman without. 1 is perfect, 0.5 a coin toss. |
| Batch normalisation | Rescales the numbers inside a network to a steady range, so training stays stable. |
| Bootstrap | Resampling the test women 1,000 times to see how much a result could vary. It gives the 95% intervals. |
| Calibration slope | 1 means honest risks; below 1, too extreme (overconfident); above 1, too timid. |
| Case-control study | Compares women with the disease (cases) with women without it (controls), looking back at their history. |
| Cross-validation | Splitting the development women into parts, training on some and scoring on the rest, in turn. |
| Development set | The 1,996 Brazilian women used to train and tune the models. |
| Dropout | Switching off random units during training, so the network cannot memorise. |
| Early stopping | Stopping training once the held-out log-loss has not improved for 15 epochs. |
| Ectopic pregnancy (EP) | A pregnancy implanted outside the uterine cavity; about 97% are in a fallopian tube. |
| Embedding | A short list of learned numbers that stands for a category, such as "bleeding". |
| Epoch | One pass of training through all the training women. |
| Fine-tuning | Training an already trained network a little more on new data. |
| Free fluid | Fluid, often blood, seen in the pelvis on ultrasound. |
| Gestational sac | The fluid-filled sac around the early embryo; the first sign of pregnancy on a transvaginal scan, from about 5 weeks. |
| hCG | Human chorionic gonadotropin, the pregnancy hormone, measured in blood in mIU/mL. |
| Hyperparameter | A setting chosen before training, such as the number of layers. |
| Inconclusive scan | A first scan that is normal or shows only free fluid or an adnexal mass. |
| Learning rate | How big each nudge to the weights is. |
| Logistic regression | A points score per fact, added up and turned into a risk by an S-shaped curve. |
| Logit (log-odds) | ln(risk ÷ (1 − risk)). A risk of 50% is 0, and 8.5% is −2.4. |
| Log-loss | The average of −ln(probability given to what happened); lower is better. Also called binary cross-entropy. |
| Observed/expected (O/E) | Real EPs divided by EPs predicted. 1 is right; above 1, risk is underestimated. |
| Odds ratio (OR) | How many times a factor multiplies the odds of EP. "Adjusted" means the other factors are held equal. |
| Oracle | The true-risk model, known because the data are synthetic; no model can beat it. |
| Overfitting | Learning noise in the training women that does not carry over to new women. |
| Parameter (weight) | A number the network learns during training. |
| Pregnancy of unknown location | A positive pregnancy test with no pregnancy seen inside or outside the uterus. |
| Pseudosac | Fluid in the uterine cavity of an ectopic pregnancy that can look like a sac; it has no yolk sac. |
| Random search | Trying settings picked at random and keeping the best. |
| Recalibration | Refitting two numbers on local records so the percentages fit the new hospital. |
| Residual connection | A shortcut that adds a block's input to its output (ResNet). |
| Seed | The random starting point of a training run. |
| Self-attention | Lets each input look at every other input and weigh what matters together (FT-Transformer). |
| Sensitivity | The share of women with EP whom the model flags. |
| Specificity | The share of women without EP whom the model clears. |
| Sparsemax | Like softmax, but it can give a feature exactly zero weight (TabNet). |
| Synthetic data | Records generated by a program to match published figures, not real patients. |
| Test set | The 499 held-out Brazilian women, used once at the end. |
| Transfer learning | Reusing a trained network as the starting point for a new setting. |
| Transvaginal ultrasound | A scan through the vagina; the best way to see an early pregnancy. |
| Tubal ring | The ring-shaped mass of a tubal ectopic pregnancy on ultrasound, also called the bagel sign. |
| Yolk sac | A small bright ring inside the gestational sac. It confirms that the pregnancy is inside the uterus. |
