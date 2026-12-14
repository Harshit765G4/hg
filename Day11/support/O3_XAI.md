# XAI
* **Plain meaning: Explainable AI** means showing why a model made a call, not just handing over a yes/no score.
* **example:** Instead of a credit app saying "Declined", it says "High debt-to-income pushed the score down."
* **Speaking cue:** "Accuracy tells you if the model is right; XAI tells you if it is right for the right reason."

#### How XAI Evolved (Chronology)
- 
    - **stage 1 — Glass-box models:**
        - Early systems used rules or weights you could read directly—for example, a loan checklist where "income under ₹30k = review."
    - **stage 2 — Black-box accuracy boom:**
        - Deep networks and ensembles boosted accuracy but hid the reasoning—for example, a camera model spotting defects without pointing to the scratch.
    - **stage 3 — Local & model-agnostic probes:**
        - Tools like LIME and SHAP explained single predictions after training—for example, listing which telemetry spikes drove one SLA alert.
    - **stage 4 — Gradient & visual attribution**
        - Vision and sequence methods like Grad-CAM and saliency maps highlighted active regions—for example, shading the exact heat zone on a thermal scan.
    - **stage 5 — Grounded & counterfactual checks:** Modern workflows test "what-if" edits and citations—for example, showing that dropping queue depth from 95 to 15 flips an alert to healthy. 

### Local vs. Global Explanations
*    - **Local (one case):** Explains a single decision—for example, why Match #42 had an 82% win probability.
     - **Global (whole model):** Summarizes average drivers across all data—for example, showing death-over economy matters more on average than dew factor.
     - **Speaking cue:** Local is a receipt for one customer; global is the store's overall policy.

### Faithfulness vs. Plausibility
* - **Plausibility** : A story that sounds sensible to a human—for example, claiming a model used dew because cricket commentators mention dew.
    - **Faithfulness:** : A check that matches the model's actual math—for example, perturbing the feature and watching the probability actually drop.
    - **Speaking cue:** : Never confuse a good story with a true causal readout.
    


    