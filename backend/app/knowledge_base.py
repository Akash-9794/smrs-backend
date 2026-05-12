MEDICAL_KNOWLEDGE = {
    "sustained_hypertension": {
        "meaning": "Blood pressure appears high during normal daily life, not only at the doctor's office.",
        "next_step": "Discuss blood pressure treatment, lifestyle changes, and monitoring with your doctor.",
        "urgency": "follow_up",
    },
    "white_coat_hypertension": {
        "meaning": "Blood pressure may rise mainly during clinic visits because of stress or anxiety.",
        "next_step": "Ask whether home or ambulatory monitoring should continue.",
        "urgency": "monitor",
    },
    "high_hba1c": {
        "meaning": "Average blood sugar has been high over the last few months.",
        "next_step": "Ask your doctor if diabetes treatment or lifestyle changes need adjustment.",
        "urgency": "follow_up",
    },
    "low_hemoglobin": {
        "meaning": "Low hemoglobin can suggest anemia or blood loss, depending on the context.",
        "next_step": "Ask whether iron studies, B12, folate, or other tests are needed.",
        "urgency": "follow_up",
    },
    "high_tsh": {
        "meaning": "A high TSH can suggest an underactive thyroid pattern.",
        "next_step": "Ask whether free T4 testing or thyroid treatment is needed.",
        "urgency": "follow_up",
    },
    "high_creatinine": {
        "meaning": "High creatinine can suggest reduced kidney filtering function.",
        "next_step": "Ask your doctor how your kidney function compares with past results.",
        "urgency": "follow_up",
    },
    "critical_result": {
        "meaning": "The report contains a term that may need urgent clinical attention.",
        "next_step": "Contact your doctor promptly or seek urgent care if you have severe symptoms.",
        "urgency": "urgent",
    },
}


TERM_EXPLANATIONS = {
    "hypertension": "high blood pressure",
    "sustained hypertension": "high blood pressure that is present outside the clinic too",
    "white-coat hypertension": "blood pressure that is mainly high at the doctor's office",
    "ambulatory": "measured during normal daily life",
    "impression": "doctor's conclusion",
    "elevated": "higher than expected",
    "reduced": "lower than expected",
    "positive": "found or detected",
    "negative": "not found or not detected",
}
