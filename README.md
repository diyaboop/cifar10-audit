# CIFAR-10 Robustness & Fairness Audit

## Live Dashboard
**[https://diyaboop.github.io/cifar10-audit/dashboard.html](https://diyaboop.github.io/cifar10-audit/dashboard.html)**

Interactive audit findings — bias, robustness, and calibration in one place.

---

## What this is
Most CIFAR-10 projects stop at accuracy. This one asks harder questions:
- Which classes does the model fail on systematically?
- Does it know when it's wrong?
- How does performance degrade under real-world conditions?

A three-module responsible AI audit pipeline applied to a standard image 
classifier — surfacing bias, robustness failures, and calibration issues 
that aggregate accuracy metrics hide.

---

## Key Findings

### Bias Audit
- **32.8 percentage point accuracy gap** between best class (automobile: 91.4%) 
  and worst class (cat: 58.6%) — statistically significant (Z=16.9, p<0.001)
- **Cat/dog confusion is asymmetric** — 183 cats misclassified as dog vs 
  77 dogs misclassified as cat (2.4x asymmetry)
- **Bird is the most scattered class** — misclassified across 7 different classes

### Robustness Audit
- **Rotation is the most damaging perturbation** — 15° tilt drops accuracy 
  from 81.2% to 69.5%, 45° drops to 35.6%
- **Noise degrades faster than brightness** — std=0.3 noise drops accuracy 
  to 59.9% vs brightness factor=0.5 drops to 67.3%
- Model is not rotation-invariant — a fundamental CNN limitation

### Calibration Audit
- **54% of all predictions land in the 90-100% confidence bucket** — 
  systematic overconfidence in certainty distribution
- **162 wrong predictions made with >90% confidence** — no warning signal 
  for operators relying on confidence scores
- Calibration curve closely tracks the diagonal — confidence values are 
  meaningful when they do vary

---

## Model
- Architecture: 3-layer CNN with BatchNorm, Dropout, data augmentation
- Dataset: CIFAR-10 (60,000 images, 10 classes)
- Test accuracy: 81.17% (20 epochs, Adam optimizer, lr=0.001)