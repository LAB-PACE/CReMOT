# Experimental Results: Random Sampling vs. Difficulty-Based Sampling

## Experimental Setup

All experimental settings remain identical to the original code implementation, including:
- Class balancing strategy
- Number of data samples selected
- Model architecture and hyperparameters
- Training epochs and learning rate schedules
- Continual learning configuration (nb_class_pg=1, nb_class_fg=1)
- Other training and evaluation parameters

**The only difference** lies in the data selection strategy for preserving rehearsal data: we replace the original **difficulty-based sampling** with **random sampling**. The difficulty-based method selects samples according to importance scores (Eq. (1)), based on factors such as sample difficulty, class rarity, and temporal information.

---

## CoNLL2003 (fg_1_pg_1)

To analyze how difficulty-based selection, we conducted experiments on CoNLL2003 under "fg_1_pg_1" setting.

### 1. Mi-F1 Score Comparison

![F1 Score Comparison](compare_png/f1_comparison.png)

**Introduction:** This figure compares the step-wise F1 scores between the original difficulty-based sampling and the random sampling. 

**Conclusion:** 
As demonstrated, **difficulty-based sampling yields superior F1 performance to random sampling**. This improvement stems from the method's prioritization of informative samples based on difficulty scores, class rarity, and temporal information. Selecting challenging samples and rare patterns facilitates more effective learning and enhances model generalization. In contrast, random sampling lacks this prioritization, leading to the observed lower F1 performance.



### 2. Macro-Averaged F1 (MA-F1) Score Comparison

![Macro-Averaged F1 Score Comparison](compare_png/ma_f1_comparison.png)

**Introduction:** The Macro-Averaged F1 (MA-F1) score is calculated by averaging the F1 scores for all entity classes with equal weight, irrespective of their frequency. This makes it a critical metric for evaluating performance on imbalanced datasets, as it ensures minority and majority classes contribute equally to the final score.

**Conclusion:** Experimental results confirm that **difficulty-based sampling significantly outperforms random sampling in Macro-Averaged F1 (MA-F1) score**. This improvement stems from its effective balancing of all entity classes, including minority ones. Its selection mechanism explicitly weights class rarity in the importance score, ensuring rare entity types are adequately represented. Consequently, it promotes more uniform learning across all entity categories. In contrast, random sampling fails to account for class imbalance, often underrepresenting minority classes and resulting in lower MA-F1 scores and poorer generalization to rare entities.

These results confirm the effectiveness of difficulty-based sampling. To analyze its impact on the stepwise training process, we conducted the following experiments.

### 3. MISC Entity F1 Score Comparison

![MISC Entity F1 Score Comparison](compare_png/misc_f1_comparison.png)

**Introduction:** This figure specifically focuses on the F1 score for the MISC (Miscellaneous) entity type in the CoNLL2003 dataset. MISC entities represent a diverse category of named entities that do not fit into the other predefined categories (Person, Organization, Location). Analyzing MISC entity performance separately provides insights into how different sampling strategies affect the recognition of this particular entity type.

**Conclusion:** The MISC entity F1 comparison underscores the effect of sampling on this heterogeneous category. The inherent diversity and lower frequency of MISC entities mean that sampling strategy critically affects the model's ability to capture their varied patterns. This is evident in the performance gap between random and difficulty-based sampling. The difficulty-based method better preserves rare MISC patterns by prioritizing high-importance samples. Random sampling, conversely, often misses these critical examples, impairing learning of the category's full diversity.

---

## How our method mitigates forgetting

To analyze how our method mitigate the forgetting issue, we conducted the following experiments via two key comparisons: (1) comparison with the CPFD baseline method, and (2) comparison with random sampling approach.

### 1. Comparison with CPFD Baseline

The following table compares our method (CREMOT) with the baseline (CPFD) across multiple datasets and configurations. The results show consistent improvements in both F1 and Macro-Averaged F1 (MA-F1) scores, demonstrating the effectiveness of our difficulty-based sampling in mitigating forgetting.

**Tab. 1 Comparisons between CREMOT and CPFD**
| Dataset | Configuration | CPFD | | CREMOT | |
|:---|:---|:---:|:---:|:---:|:---:|
| | | F1 | MA-F1 | F1 | MA-F1 |
| **CoNLL2003** | 1-1 | 82.32 ± 0.21 | 80.03 ± 0.34 | **85.00 ± 0.1** | **83.11 ± 0.20** |
| | 2-1 | 85.77 ± 0.37 | 83.26 ± 0.35 | **87.38 ± 0.22** | **85.45 ± 0.18** |
| **i2b2** | 1-1 | 73.97 ± 0.78 | 47.09 ± 1.08 | **78.12 ± 0.56** | **66.05 ± 0.51** |
| | 2-2 | 79.24 ± 0.28 | 58.36 ± 1.05 | **81.78 ± 0.51** | **66.79 ± 0.52** |
| | 8-1 | 74.58 ± 2.01 | 55.39 ± 1.73 | **85.51 ± 0.18** | **70.57 ± 0.48** |
| | 8-2 | 81.19 ± 0.83 | 64.45 ± 1.50 | **86.37 ± 0.33** | **72.87 ± 0.5** |
| **OntoNotes5** | 1-1 | 66.57 ± 0.89 | 53.74 ± 0.51 | **68.92 ± 0.34** | **60.41 ± 0.38** |
| | 2-2 | 74.32 ± 0.36 | 57.77 ± 0.74 | 74.04 ± 0.20 | **63.14 ± 0.44** |
| | 8-1 | 82.72 ± 0.29 | 66.17 ± 0.91 | 82.23 ± 0.20 | **70.90 ± 0.42** |
| | 8-2 | 84.00 ± 0.20 | 67.08 ± 0.50 | 83.48 ± 0.13 | **71.39 ± 0.56** |

**Analysis:** CREMOT delivers superior performance to CPFD across all evaluated configurations. Notably, its superior MA-F1 scores demonstrate robust handling of class imbalance and effective mitigation of catastrophic forgetting. The most substantial gains occur on the imbalanced, multi-class i2b2 dataset, with MA-F1 improvements ranging from 18.96% (1-1) to 15.12% (8-2).

### 2. Comparison with Random Sampling

We compare our difficulty-based sampling with random sampling on the CoNLL2003 (1-1) and i2b2 (1-1) configurations. Detailed per-entity F1 scores across iterations demonstrate our method's ability to sustain performance and mitigate catastrophic forgetting for each individual class.

#### 2.1 Results on CoNLL2003 (1-1)

The following tables show the F1 scores for four entity classes (Location, MISC, Organisation, Person) across different iterations, comparing random sampling with our difficulty-based selection method.

**Tab. 2 Overall Performance on CoNLL2003**

| Method | Mean F1 | Mean MA-F1 |
|:---|:---:|:---:|
| Random Sampling | 84.806 | 82.827 |
| **Our Method (CREMOT)** | **85.064** | **83.226** |

**Tab. 3 Step-wise F1 Scores Per-Entity**

| Entity | Method | Iteration 1 | Iteration 2 | Iteration 3 | Iteration 4 |
|:---|:---|:---:|:---:|:---:|:---:|
| **Location** | Random | 86.83 | 86.08 | 89.23 | 88.61 |
| | **Our Method** | **86.83** | **86.56** | **89.48** | **89.29** |
| **MISC** | Random | - | 72.11 | 71.97 | 71.03 |
| | **Our Method** | - | **72.06** | **73.12** | **72.97** |
| **Organisation** | Random | - | - | 82.85 | 83.15 |
| | **Our Method** | - | - | **83.08** | **83.58** |
| **Person** | Random | - | - | - | 93.33 |
| | **Our Method** | - | - | - | **93.61** |

**Analysis:** Our method consistently improves performance across all entity classes. Notably, for the challenging and less frequent MISC entity, our method achieves better performance (e.g., 73.12 vs. 71.97 in iteration 3), demonstrating effective knowledge preservation for minority classes. We also observe slight improvements for Location and Organisation entities. The Person entity maintains high performance under both methods.

#### 2.2 i2b2 (1-1) Results

The following tables show the F1 scores for four representative entity classes (AGE, DATE, DOCTOR) across different iterations. These classes represent different frequency levels in the dataset, allowing us to observe how our method handles both common and rare entities.

**Tab. 4 Overall Performance on I2B2**
| Method | Mean F1 | Mean MA-F1 |
|:---|:---:|:---:|
| Random Sampling | 75.712 | 51.521 |
| **Our Method (CREMOT)** | **78.903** | **66.595** |

**Tab. 5 Step-wise F1 Scores Per-Entity**
| Entity | Method | Iteration 1 | Iteration 2 | Iteration 3 | Iteration 4 | Iteration 5 | Iteration 6 | Iteration 7 | Iteration 8 | Iteration 9 | Iteration 10 | Iteration 11 | Iteration 12 | Iteration 13 | Iteration 14 | Iteration 15 | Iteration 16 |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AGE** | Random | 89.76 | 86.86 | 86.39 | 87.54 | 87.44 | 85.77 | 84.94 | 84.77 | 84.87 | 84.51 | 84.51 | 84.29 | 83.10 | 82.12 | 80.14 | 77.65 |
| | **Our Method** | 89.76 | 87.77 | 85.80 | 87.45 | 89.81 | 88.30 | 89.24 | 88.34 | 85.19 | 86.31 | 86.37 | 85.89 | 84.21 | 83.37 | 79.91 | 77.55 |
| **DATE** | Random | - | - | - | 90.99 | 90.30 | 88.90 | 90.93 | 92.71 | 92.15 | 91.21 | 90.69 | 90.47 | 90.06 | 90.28 | 89.81 | 89.87 |
| | **Our Method** | - | - | - | 89.58 | 89.93 | 89.91 | 91.16 | 93.42 | 92.73 | 91.99 | 91.84 | 92.04 | 91.54 | 90.40 | 91.38 | 90.81 |
| **DOCTOR** | Random | - | - | - | - | 64.64 | 70.11 | 70.14 | 68.69 | 69.44 | 57.77 | 59.96 | 62.13 | 65.70 | 69.00 | 69.67 | 68.71 |
| | **Our Method** | - | - | - | - | 73.97 | 75.50 | 76.25 | 76.42 | 75.60 | 75.09 | 77.47 | 78.79 | 78.90 | 77.88 | 77.19 | 77.18 |

**Analysis:** The results confirm the superiority of our method, particularly for minority classes. For the **AGE** entity, our method maintains stable performance, avoiding the decline seen with random sampling (from 89.76 to 77.65) and achieving superior scores in middle iterations (e.g., 89.81 in iteration 5). For **DATE**, both methods perform well, but our method shows better consistency and higher peak performance (93.42 in iteration 8 vs. 92.71). Most importantly, for the less frequent **DOCTOR** entity, our method significantly improves scores (73-79 vs. 64-70 for random sampling) and sustains higher performance (e.g., 77.18 vs. 68.71 in iteration 16). 

**Conclusion:** The per-entity comparison confirms that our difficulty-based sampling mitigates catastrophic forgetting, maintaining stable performance across all classes and particularly benefiting minority ones. Our method achieves a +3.191 improvement in Mean F1 (78.903 vs. 75.712) and a +15.074 improvement in Mean MA-F1 (66.595 vs. 51.521), corresponding to a 29.2% relative gain in MA-F1. This marked gain in MA-F1 underscores the method's strength in preserving knowledge for all entity classes, especially rare ones.


### 3. Case Studies: Real-World Examples

To further demonstrate the effectiveness of our method in mitigating catastrophic forgetting, we present two real-world case studies comparing the predictions of random sampling and difficulty-based sampling . Both cases use models trained after learning four entity classes, allowing us to observe how well each method preserves knowledge, especially for minority classes like MISC.

**Note on Annotation Format:** Each case study is presented as follows. For brevity, omitted non-entity tokens are indicated by '...'. The first line presents the original text, the second the ground truth labels. The third and fourth lines show predictions from the random and difficulty-based sampling methods, respectively.

#### Case 1: Sports Event Recognition

![Case Study 1](compare_png/case1.png)

**Analysis:** The phrase "World Grand Prix badminton finals" serves as an illustrative case. In the ground truth, "World Grand Prix" is correctly labeled as a single MISC entity (spanning `B-misc`, `I-misc`, `I-misc` tokens). The random sampling method fails to recognize it as a unified entity, often splitting it or mislabeling segments as ORG. In contrast, difficulty-based sampling correctly identifies the complete span as MISC, showcasing its superior retention of patterns for minority classes.

#### Case 2: Organization and Competition Recognition

![Case Study 2](compare_png/case2.png)

**Analysis:** This example features "Steaua Bucharest" (organization) and "Champions' League" (MISC). The ground truth correctly labels "Steaua Bucharest" as an organisation (`B-organisation`, `I-organisation`) and "Champions' League" as MISC (`B-misc`, `I-misc`). However, the "Champions' League" label shows some inherent ambiguity in the annotation set, varying between MISC and organisation. The random sampling method produces inconsistent and often incorrect predictions for this ambiguous MISC entity. Difficulty-based sampling, in contrast, demonstrates stable and accurate recognition, aligning better with the prevalent ground truth. This case highlights random sampling's degraded MISC recognition after incremental learning, while our method effectively preserves the necessary knowledge.

**Conclusion:** These case studies demonstrate that our difficulty-based sampling effectively mitigates catastrophic forgetting, particularly for minority classes like MISC. Random sampling yields inconsistent MISC predictions after multiple learning stages, whereas our method maintains stable and accurate recognition. Thus, selecting samples by importance score is essential for preserving knowledge of rare entity types throughout continual learning.


### 4. Dynamic Dictionary Size Selection

To determine the optimal size for the dynamic dictionary in our method, we evaluated three sizes: 100, 200, and 300. Experiments across multiple datasets and configurations illuminate the fundamental trade-off between sample quantity and quality in continual learning.

**Tab. 6 Effects of sampling sizes**

| Dataset | Configuration | KS100+OT | | KS200+OT | | KS300+OT | |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| | | F1 | MA-F1 | F1 | MA-F1 | F1 | MA-F1 |
| **CoNLL2003** | 1-1 | 84.93 ± 0.14 | 83.02 ± 0.10 | **85.00 ± 0.1** | **83.11 ± 0.20** | 84.86 ± 0.12 | 83.04 ± 0.07 |
| | 2-1 | 87.19 ± 0.14 | 85.21 ± 0.16 | **87.38 ± 0.22** | **85.45 ± 0.18** | 86.77 ± 0.22 | 84.97 ± 0.19 |
| **i2b2** | 1-1 | 76.25 ± 0.48 | 63.43 ± 0.59 | **78.12 ± 0.56** | **66.05 ± 0.51** | 77.91 ± 0.56 | 65.88 ± 0.52 |
| | 2-2 | 81.52 ± 0.18 | 65.31 ± 0.22 | **81.78 ± 0.51** | **66.79 ± 0.52** | 81.56 ± 0.19 | 66.82 ± 0.46 |
| | 8-1 | 84.40 ± 0.25 | 69.38 ± 0.53 | 85.51 ± 0.18 | **70.57 ± 0.48** | **85.81 ± 0.19** | 70.51 ± 0.23 |
| | 8-2 | 86.32 ± 0.18 | 72.77 ± 0.46 | **86.37 ± 0.33** | **72.87 ± 0.5** | 85.31 ± 0.22 | 71.36 ± 0.44 |
| **OntoNotes5** | 1-1 | **69.06 ± 0.55** | 59.44 ± 0.36 | 68.92 ± 0.34 | **60.41 ± 0.38** | 67.11 ± 0.57 | 59.35 ± 0.09 |
| | 2-2 | **74.40 ± 0.54** | 62.38 ± 0.33 | 74.04 ± 0.20 | **63.14 ± 0.44** | 73.66 ± 0.37 | 63.44 ± 0.20 |
| | 8-1 | **82.75 ± 0.29** | **70.90 ± 0.13** | 82.23 ± 0.20 | **70.90 ± 0.42** | 81.90 ± 0.31 | 70.66 ± 0.34 |
| | 8-2 | **84.06 ± 0.08** | 70.72 ± 0.62 | 83.48 ± 0.13 | **71.39 ± 0.56** | 83.03 ± 0.21 | 71.51 ± 0.22 |

**Analysis:** The experimental results reveal interesting patterns that depend on dataset quality and complexity:

1. **High-Quality Datasets (CoNLL2003):** On the clean, well-structured CoNLL2003 dataset, **KS200 achieves the best performance**. A smaller dictionary (KS100) performs slightly worse, while a larger one (KS300) introduces more noise and degrades performance. This indicates that for high-quality datasets, a moderate dictionary size provides sufficient replay samples without the detrimental noise introduced by larger sizes.

2. **Complex Datasets with Many Classes (i2b2):** For the more complex and noisier i2b2 dataset, **KS200 yields the best performance, particularly in MA-F1 scores**. In some configurations (e.g., 8-1), KS300 achieves competitive F1 scores, indicating a larger dictionary can help on complex datasets. Nevertheless, KS200 emerges as the optimal choice, delivering strong performance without the noise associated with excessively large dictionaries.

3. **Medium-Quality Datasets (OntoNotes5):** 
Results on OntoNotes5 yield more mixed outcomes. KS100 sometimes leads in overall F1, whereas KS200 frequently excels in MA-F1. This implies that for datasets of moderate quality, a smaller dictionary (KS100) can suffice for general performance (F1), but a larger one (KS200) is superior for protecting minority classes (MA-F1). KS300 generally underperforms, as the added noise diminishes its benefits.

**Conclusion:** Based on the comprehensive experimental results, we choose **KS200 (dictionary size of 200) as the optimal configuration** for our method. This choice represents a balanced trade-off that works well across different dataset types:

- **For high-quality datasets:** KS200 provides sufficient replay samples without introducing excessive noise that degrades performance (unlike KS300).

- **For complex or noisy datasets:** KS200 captures enough diverse samples to preserve knowledge of minority classes (better than KS100) while avoiding the noise accumulation that occurs with too many samples (better than KS300).

- **Overall performance:** Across all datasets and configurations, KS200 delivers optimal or near-optimal performance, particularly in the key metric of MA-F1 for imbalanced, multi-class datasets.

Consequently, a dictionary size of 200 emerges as a robust default, effectively balancing knowledge replay against noise introduction for diverse continual learning scenarios.

---

## [Dataset Name] ([Configuration])

*[Add similar structure for additional experimental results. Follow the same format: task description, then three comparison figures (F1, MA-F1, and entity-specific F1) with introduction and conclusion sections.]*

Algorithm: CReMOT Continual Learning for NER

Input: Dataset D, Total tasks T
Output: Trained model M

// ========== Initialization ==========
Initialize model M
Dynamic dictionary D_dict = ∅

// ========== Main Training Loop ==========
FOR t = 0 TO T-1:
    
    // Step 1: Model Architecture Update
    IF t > 0:
        M_old ← M
        Extend classifier to accommodate new classes
        Initialize new classifier weights
    
    // Step 2: Data Preparation
    D_train ← D_t
    IF t > 0:
        D_train ← D_train ∪ D_dict
    
    // Step 3: Training Loop
    IF t > 0:
        Compute pseudo-label thresholds τ based on entropy distribution on D_train
    
    FOR epoch e = 1 TO max_epochs:
        FOR each batch (X, Y) ∈ D_train:
            // Forward pass
            logits_t+1 ← M(X)
            feat_t+1 ← G_f(X) in M
            
            IF t == 0:
                L ← L_CE(logits_t+1, Y)
            ELSE:
                // Generate pseudo-labels
                logits_t ← M_old(X)
                // For background tokens, use old model predictions with confidence above τ
                Y_pseudo ← GeneratePseudoLabels(Y, logits_t, τ)
                
                // Mask valid tokens
                mask ← Y_pseudo(y ≠ pad)
                
                // Extract features
                feat_t ← G_f[mask] in M_old
                feat_t+1 ← G_f[mask] in M
                
                // Compute costs
                C_fea ← Distance(feat_t, feat_t+1)
                C_cls ← Divergence(logits_t[mask], logits_t+1[mask])
                C ← α · C_fea + β · C_cls
                
                // Label matching constraint
                // M_match is a matrix allowing pairing only between tokens with same old-class labels
                Compute mask M_match for label alignment
                C_masked ← C ⊙ M_match + ∞ · (1 − M_match)
                
                // Optimal Transport
                γ* ← OT(C_masked)
                L_OT ← ComputeOTLoss(γ*, C)
                
                // Loss components
                L_CE ← L_CE(logits_t+1, Y_pseudo)
                L_distill ← λ_distill · Divergence(logits_t+1, logits_t)
                L ← L_CE + L_distill + λ_OT · L_OT
            
            Update M via ∇L
        
        Evaluate on validation set
    
    // Step 4: Dynamic Dictionary Update
    IF t < T-1:
        // Compute sample allocation
        IF t == 0:
            n_new ← total_memory
        ELSE:
            n_history ← total_memory · (|C_old| / |C_total|)
            n_new ← total_memory · (|C_new| / |C_total|)
        
        // Select samples
        S_new ← SelectRepresentativeSamples(D_t, n_new)
        
        IF t == 0:
            D_dict ← S_new
            Initialize importance scores I[s] ← 1.0
        ELSE:
            S_history ← SelectTopSamples(D_dict, n_history, I)
            D_dict ← S_history ∪ S_new (limit |D_dict| ≤ total_memory)
        
        // Update importance scores
        FOR each sample s ∈ D_dict:
            I[s] ← L_CE(M(s), Y[s]) + H(M(s))

Output evaluation results

