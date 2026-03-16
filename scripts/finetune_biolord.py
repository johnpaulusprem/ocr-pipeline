"""
Fine-tune BioLORD-2023 on the mega corpus for ABDM HI Type classification.

Uses SetFit (few-shot fine-tuning for sentence-transformers):
- Takes labelled phrases from the mega corpus
- Creates training pairs per HI Type
- Fine-tunes BioLORD-2023 contrastively
- Saves the fine-tuned model to src/fhir_service/models/biolord-hitype/

Usage:
    PYTHONPATH=src .venv/bin/python scripts/finetune_biolord.py
"""
import sys
import os
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, '/Users/srinivaasant/OCR/megacorpusocr')

from mega_corpus_part1 import PRESCRIPTION_CORPUS, DIAGNOSTIC_REPORT_CORPUS
from mega_corpus_part2 import (
    DISCHARGE_SUMMARY_CORPUS, OP_CONSULTATION_CORPUS,
    IMMUNIZATION_RECORD_CORPUS, WELLNESS_RECORD_CORPUS,
    HEALTH_DOCUMENT_RECORD_CORPUS,
)

# ── Step 1: Build training data from mega corpus ──

def flatten_corpus(corpus: dict) -> list[str]:
    """Flatten a corpus dict of lists into a single list of strings."""
    items = []
    for key, values in corpus.items():
        if isinstance(values, list):
            items.extend([str(v) for v in values])
        elif isinstance(values, dict):
            for sub_values in values.values():
                if isinstance(sub_values, list):
                    items.extend([str(v) for v in sub_values])
    return items


HI_TYPE_CORPORA = {
    "Prescription": PRESCRIPTION_CORPUS,
    "Diagnostic Report": DIAGNOSTIC_REPORT_CORPUS,
    "Discharge Summary": DISCHARGE_SUMMARY_CORPUS,
    "OP Consultation": OP_CONSULTATION_CORPUS,
    "Immunization Record": IMMUNIZATION_RECORD_CORPUS,
    "Wellness Record": WELLNESS_RECORD_CORPUS,
    "Health Document Record": HEALTH_DOCUMENT_RECORD_CORPUS,
}


_DOCUMENT_LEVEL_PHRASES = {
    "Prescription": [
        "Prescription Date Prescription No Patient Information Name Age List of Prescribed Medications",
        "Rx prescribed medications tablet capsule dosage frequency route physician signature",
        "Tab Paracetamol 500mg 1-0-1 for 5 days oral after food",
        "Cap Amoxicillin 250mg TID for 7 days",
        "Medication Name Purpose Dosage Route Frequency Duration",
        "Prescribed by Dr physician registration number medical council",
        "Prescription for patient diagnosis medications advised follow up",
        "Drug name dose form route frequency duration quantity refills",
        "List of Prescribed Medications Physician Name Physician Phone Physician Signature",
        "Removes phlegm Expectorant Oral 1 tablet Every 4 hours",
        "For fever Paracetamol Oral 1 tablet Every 4 hours",
        "Anti-biotic Oral Every 8 hours 500mg Bacterial infection",
        "Vitamin C Immune system Oral Once a day 500mg",
        "prescription pad letterhead doctor clinic Rx symbol",
        "SOS PRN as needed when required if necessary",
        "before food after food with food empty stomach bedtime",
        "OD BD TID QID SOS AC PC HS",
    ],
    "Diagnostic Report": [
        "Laboratory Investigation Report Test Name Observed Value Reference Range Method",
        "CBC Hemoglobin WBC Platelet Count RBC MCV MCH MCHC RDW",
        "specimen collected date reported date sample blood serum urine",
        "Department of Laboratory Medicine Hematology Biochemistry Microbiology",
        "normal abnormal high low critical reference range units",
        "NABL accredited laboratory certified ISO 15189",
        "test result value unit method instrument analyzer",
    ],
    "Discharge Summary": [
        "Date of Admission Date of Discharge Hospital Stay Duration",
        "Admission diagnosis discharge diagnosis final diagnosis condition at discharge",
        "clinical course hospital stay treatment given procedure performed",
        "discharge medications instructions follow up appointment",
        "patient admitted with complaints of presenting illness history",
        "condition at discharge stable improved referred transferred",
    ],
    "OP Consultation": [
        "Outpatient consultation chief complaint presenting complaints history",
        "Clinical examination findings vital signs general examination",
        "Provisional diagnosis differential diagnosis assessment plan",
        "Investigations advised treatment plan medications prescribed",
        "Follow up review after advised to come if symptoms persist",
        "consultation note doctor clinic OPD registration",
    ],
    "Immunization Record": [
        "Vaccination record immunization schedule dose administered",
        "Vaccine name manufacturer lot number expiry date site route",
        "BCG DPT OPV MMR Hepatitis B Pentavalent Rotavirus",
        "dose number booster primary series catch up schedule",
    ],
    "Wellness Record": [
        "Health checkup wellness screening preventive care annual physical",
        "BMI Body Mass Index height weight blood pressure pulse rate",
        "routine examination general health assessment fitness certificate",
        "wellness package master health checkup executive checkup",
    ],
    "Health Document Record": [
        "Medical certificate fitness certificate sick leave certificate",
        "Health record document medical history past records",
        "Referral letter transfer summary medical report",
        "Patient health information clinical document",
    ],
}


def build_training_data(max_per_type: int = 200) -> tuple[list[str], list[str]]:
    """Build (texts, labels) from the mega corpus.

    Creates training sentences by:
    1. Using individual terms as short phrases
    2. Combining 3-5 terms from same type into synthetic sentences
    """
    texts = []
    labels = []

    for hi_type, corpus in HI_TYPE_CORPORA.items():
        items = flatten_corpus(corpus)
        if not items:
            continue

        # Strategy 1: Individual terms (good for keyword-level understanding)
        selected = random.sample(items, min(max_per_type // 2, len(items)))
        for item in selected:
            texts.append(item)
            labels.append(hi_type)

        # Strategy 2: Synthetic sentences (3-5 terms combined)
        for _ in range(min(max_per_type // 2, len(items))):
            n = random.randint(3, min(5, len(items)))
            combo = " ".join(random.sample(items, n))
            texts.append(combo)
            labels.append(hi_type)

        # Strategy 3: Realistic document-level phrases (what OCR actually produces)
        doc_phrases = _DOCUMENT_LEVEL_PHRASES.get(hi_type, [])
        for phrase in doc_phrases:
            texts.append(phrase)
            labels.append(hi_type)

    print(f"Built {len(texts)} training examples across {len(HI_TYPE_CORPORA)} HI Types")
    for hi_type in HI_TYPE_CORPORA:
        count = labels.count(hi_type)
        print(f"  {hi_type:30s}: {count} examples")

    return texts, labels


# ── Step 2: Fine-tune with SetFit ──

def finetune(output_dir: str = "src/fhir_service/models/biolord-hitype"):
    from setfit import SetFitModel, SetFitTrainer
    from datasets import Dataset

    print("\n=== Building training data from mega corpus ===")
    random.seed(42)
    texts, labels = build_training_data(max_per_type=200)

    # Create HuggingFace Dataset
    label_names = sorted(set(labels))
    label2id = {name: i for i, name in enumerate(label_names)}
    numeric_labels = [label2id[l] for l in labels]

    dataset = Dataset.from_dict({"text": texts, "label": numeric_labels})
    # Split 90/10
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    print(f"\nTrain: {len(train_dataset)}, Eval: {len(eval_dataset)}")
    print(f"Labels: {label_names}")

    # Load BioLORD-2023 as base model
    print("\n=== Loading BioLORD-2023 base model ===")
    model = SetFitModel.from_pretrained(
        "FremyCompany/BioLORD-2023",
        labels=label_names,
    )

    # Configure trainer
    print("\n=== Fine-tuning ===")
    trainer = SetFitTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        num_iterations=20,      # Number of contrastive pairs per example
        num_epochs=1,           # Training epochs
        batch_size=16,
        column_mapping={"text": "text", "label": "label"},
    )

    # Train
    trainer.train()

    # Evaluate
    print("\n=== Evaluation ===")
    metrics = trainer.evaluate()
    print(f"Accuracy: {metrics.get('accuracy', 'N/A')}")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    print(f"\n=== Model saved to {output_dir} ===")

    # Save label mapping
    import json
    with open(os.path.join(output_dir, "label_mapping.json"), "w") as f:
        json.dump({"label2id": label2id, "id2label": {v: k for k, v in label2id.items()}}, f, indent=2)
    print(f"Label mapping saved to {output_dir}/label_mapping.json")

    # Quick test
    print("\n=== Quick test ===")
    test_texts = [
        "Tab Paracetamol 500mg 1-0-1 for 5 days",
        "Hemoglobin 12.5 g/dL Reference Range 13-17 Low",
        "Patient admitted on 15/01/2024 and discharged on 22/01/2024",
        "Chief complaint: chest pain for 3 days. Examination: BP 140/90",
        "BCG vaccine administered, dose 1, intramuscular",
        "Routine health checkup, BMI 24.5, BP 120/80",
        "Medical certificate for fitness to work",
    ]
    predictions = model.predict(test_texts)
    for text, pred in zip(test_texts, predictions):
        label_name = label_names[pred] if isinstance(pred, int) else pred
        print(f"  {text[:60]:62s} → {label_name}")

    # Realistic OCR-output tests (the prescription misclassification bug)
    print("\n=== Realistic OCR document tests ===")
    realistic_tests = [
        ("Prescription Date Prescription No 0001 Patient Information Name Age Anne Burton 30 List of Prescribed Medications Medication Name Purpose Dosage Route Frequency Paracetamol For fever 1 tablet Oral Every 4 hours Physician Name Leslie Holden", "Prescription"),
        ("Laboratory Investigation Report Hemoglobin 12.5 g/dL Reference Range 13-17 Low Method SLS", "Diagnostic Report"),
        ("Date of Admission 15/01/2024 Date of Discharge 22/01/2024 Diagnosis Acute MI Procedure Coronary Angioplasty", "Discharge Summary"),
        ("Chief complaint chest pain 3 days Examination BP 140/90 Diagnosis Suspected Angina Medications Tab Ecosprin", "OP Consultation"),
    ]
    realistic_texts = [t[0] for t in realistic_tests]
    expected_labels = [t[1] for t in realistic_tests]
    realistic_preds = model.predict(realistic_texts)
    correct = 0
    for text, pred, expected in zip(realistic_texts, realistic_preds, expected_labels):
        label_name = label_names[pred] if isinstance(pred, int) else pred
        match = "PASS" if label_name == expected else "FAIL"
        if label_name == expected:
            correct += 1
        print(f"  [{match}] Expected: {expected:25s} Got: {label_name:25s} | {text[:70]}")
    print(f"\nRealistic test accuracy: {correct}/{len(realistic_tests)} ({100*correct/len(realistic_tests):.0f}%)")


if __name__ == "__main__":
    finetune()
