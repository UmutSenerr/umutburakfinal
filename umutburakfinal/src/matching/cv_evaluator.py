"""
Bitirme Projesi — Uygulama Entegrasyon Modülü (CV Değerlendirme & İş İlanı Uyumluluk)
-------------------------------------------------------------------------------------
Klasör yapısı beklentisi:
  kayitli_modeller/
    ├── best_classic_ml_model.joblib       (Calibrated Linear SVM - Pozisyon Sınıflandırma)
    ├── tfidf_vectorizer.joblib            (TF-IDF Vektörleştirici)
    ├── label_encoder.joblib               (15 Pozisyon Etiketleyici)
    └── cv_jd_matcher_ensemble.joblib      (XGBoost + Siamese MLP - Öğrenilmiş 0-100 Uyum Modeli)

Örnek kullanım:
    from cv_evaluator import CVEvaluator

    evaluator = CVEvaluator("kayitli_modeller")
    sonuc = evaluator.evaluate(cv_text="...", job_description="...")
    print(sonuc["final_score"], sonuc["fit_label"], sonuc["predicted_role"])
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util


SKILL_TAXONOMY: Dict[str, str] = {
    "python": r"\bpython\b",
    "java": r"\bjava\b",
    "javascript": r"\b(javascript|js)\b",
    "typescript": r"\b(typescript|ts)\b",
    "c# / .net": r"(\bc#(?!\w)|(?<!\w)\.net\b|\bdotnet\b|\basp\.net\b)",
    "c++": r"\bc\+\+(?!\w)",
    "sql": r"\b(sql|mysql|postgresql|postgres|mssql|oracle|pl/sql|t-sql)\b",
    "nosql / mongodb": r"\b(mongodb|nosql|redis|cassandra|dynamodb)\b",
    "react": r"\b(react|reactjs|react\.js|next\.js|nextjs)\b",
    "angular": r"\b(angular|angularjs)\b",
    "vue": r"\b(vue|vuejs|vue\.js)\b",
    "node.js": r"\b(node\.js|nodejs|express\.js)\b",
    "html / css": r"\b(html|html5|css|css3|tailwind|bootstrap|sass)\b",
    "machine learning": r"\b(machine learning|makine öğrenmesi|makine ogrenmesi|ml)\b",
    "deep learning": r"\b(deep learning|derin öğrenme|derin ogrenme|neural network)\b",
    "nlp / llm": r"\b(nlp|natural language processing|doğal dil işleme|llm|bert|transformers|langchain|rag)\b",
    "computer vision": r"\b(computer vision|görüntü işleme|opencv|yolo)\b",
    "pytorch": r"\bpytorch\b",
    "tensorflow / keras": r"\b(tensorflow|keras)\b",
    "scikit-learn": r"\b(scikit-learn|sklearn)\b",
    "pandas / numpy": r"\b(pandas|numpy|scipy)\b",
    "xgboost / lightgbm": r"\b(xgboost|lightgbm|catboost)\b",
    "data visualization": r"\b(power bi|powerbi|tableau|matplotlib|seaborn|plotly)\b",
    "big data / spark": r"\b(spark|pyspark|hadoop|kafka|airflow|etl)\b",
    "docker": r"\bdocker\b",
    "kubernetes": r"\b(kubernetes|k8s)\b",
    "aws": r"\b(aws|amazon web services|ec2|s3|sagemaker)\b",
    "azure": r"\bazure\b",
    "gcp": r"\b(gcp|google cloud|bigquery)\b",
    "ci/cd & devops": r"\b(ci/cd|jenkins|github actions|gitlab ci|terraform|ansible)\b",
    "git": r"\b(git|github|gitlab|bitbucket)\b",
    "linux": r"\b(linux|ubuntu|bash|shell)\b",
    "cybersecurity": r"\b(network security|firewall|siem|penetration testing|pentest|iso 27001|soc|owasp)\b",
    "testing / qa": r"\b(selenium|cypress|junit|pytest|postman|test automation|qa|yazılım testi)\b",
    "rest api / graphql": r"\b(rest api|restful|fastapi|flask|django|spring boot|graphql|microservices)\b",
    "agile / scrum": r"\b(agile|scrum|kanban|jira)\b",
    "excel": r"\b(excel|vba|pivot table)\b",
    "finance / accounting": r"\b(ifrs|gaap|sap|erp|financial analysis|finansal analiz|muhasebe|bütçe|auditing|denetim)\b",
    "human resources": r"\b(recruiting|talent acquisition|işe alım|bordro|payroll|hris|performans yönetimi)\b",
    "ui/ux & design": r"\b(figma|adobe xd|photoshop|illustrator|ui/ux|wireframe)\b",
    "digital marketing / seo": r"\b(seo|sem|google analytics|google ads|social media|dijital pazarlama)\b",
}


def clean_resume_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\+?\d[\d\s\-\(\)]{7,}\d", " ", text)
    text = re.sub(r"[^\w\s\+\#\.\-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_skills(text: str) -> List[str]:
    text_low = text.lower()
    return sorted(k for k, pattern in SKILL_TAXONOMY.items() if re.search(pattern, text_low))


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


class CVEvaluator:
    """Eğitilmiş sınıflandırma + öğrenilmiş CV-JD uyumluluk ensemble modellerini çalıştırır."""

    def __init__(self, model_dir: str = "kayitli_modeller", device: str = "cpu"):
        base = Path(model_dir)
        self.tfidf = joblib.load(base / "tfidf_vectorizer.joblib")
        self.label_encoder = joblib.load(base / "label_encoder.joblib")
        self.role_classifier = joblib.load(base / "best_classic_ml_model.joblib")
        self.class_names: List[str] = list(self.label_encoder.classes_)

        self.matcher_bundle = joblib.load(base / "cv_jd_matcher_ensemble.joblib")
        self.xgb_matcher = self.matcher_bundle["xgb_model"]
        self.mlp_matcher = self.matcher_bundle["mlp_model"]
        self.matcher_weights = self.matcher_bundle["weights"]
        self.fit_classes: List[str] = self.matcher_bundle["class_names"]

        emb_name = self.matcher_bundle.get(
            "embedding_model",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.embedder = SentenceTransformer(emb_name, device=device)
        self.embedder.max_seq_length = 256

    def predict_role(self, cv_text: str, top_k: int = 3) -> List[Tuple[str, float]]:
        cleaned = clean_resume_text(cv_text)
        vec = self.tfidf.transform([cleaned])
        probs = self.role_classifier.predict_proba(vec)[0]
        top_idx = np.argsort(probs)[::-1][:top_k]
        return [(self.class_names[i], round(float(probs[i] * 100.0), 2)) for i in top_idx]

    def _build_pair_features(self, cv_text: str, job_description: str):
        words_cv = clean_resume_text(cv_text).split()
        words_jd = clean_resume_text(job_description).split()
        cv_head = " ".join(words_cv[:220]) or "empty"
        cv_mid = " ".join(words_cv[200:420]) or cv_head
        jd_head = " ".join(words_jd[:250]) or "empty"

        embs = self.embedder.encode([cv_head, cv_mid, jd_head], normalize_embeddings=True)
        e_cv_h, e_cv_m, e_jd = embs[0], embs[1], embs[2]
        e_cv_avg = e_cv_h + e_cv_m
        e_cv_avg = e_cv_avg / (np.linalg.norm(e_cv_avg) + 1e-8)

        cos_avg = float(np.dot(e_cv_avg, e_jd))
        cos_head = float(np.dot(e_cv_h, e_jd))
        cos_mid = float(np.dot(e_cv_m, e_jd))
        cos_max = max(cos_head, cos_mid)

        cv_sk = set(extract_skills(cv_text))
        jd_sk = set(extract_skills(job_description))
        matched = sorted(cv_sk.intersection(jd_sk))
        missing = sorted(jd_sk - cv_sk)
        union = len(cv_sk.union(jd_sk))
        sk_cov = len(matched) / len(jd_sk) if jd_sk else cos_avg
        sk_jac = len(matched) / union if union else 0.0

        cv_w = set(re.findall(r"[a-zA-Z0-9\+\#]{3,}", cv_text.lower()))
        jd_w = set(re.findall(r"[a-zA-Z0-9\+\#]{3,}", job_description.lower()))
        lex_cov = len(cv_w.intersection(jd_w)) / max(len(jd_w), 1)
        len_rat = min(len(cv_w), len(jd_w)) / max(len(cv_w), len(jd_w), 1)

        struct = np.array(
            [
                cos_avg, cos_head, cos_mid, cos_max,
                sk_cov, sk_jac, float(len(matched)), float(len(missing)), float(len(jd_sk)),
                lex_cov, len_rat,
            ],
            dtype=np.float32,
        )
        siamese = np.hstack([e_cv_avg, e_jd, np.abs(e_cv_avg - e_jd), e_cv_avg * e_jd, struct]).reshape(1, -1)
        return siamese, cos_avg, sk_cov, matched, missing

    def evaluate(self, cv_text: str, job_description: str) -> Dict:
        siamese_x, cos_avg, sk_cov, matched, missing = self._build_pair_features(cv_text, job_description)

        p_xgb = self.xgb_matcher.predict_proba(siamese_x)[0]
        p_mlp = self.mlp_matcher.predict_proba(siamese_x)[0]
        probs = self.matcher_weights["xgb"] * p_xgb + self.matcher_weights["mlp"] * p_mlp

        learned_score = float(probs[1] * 50.0 + probs[2] * 100.0)
        semantic_score = float(np.clip((cos_avg - 0.15) / 0.60 * 100.0, 0.0, 100.0))
        skill_score = float(np.clip(sk_cov * 100.0, 0.0, 100.0))

        # Uygulama arayüzü için öğrenilmiş model + şeffaf semantik/yetenek kırılımı
        final_score = round(0.50 * learned_score + 0.30 * semantic_score + 0.20 * skill_score, 1)
        fit_label = self.fit_classes[int(np.argmax(probs))]
        top_roles = self.predict_role(cv_text, top_k=3)

        return {
            "final_score": final_score,
            "learned_ml_score": round(learned_score, 1),
            "semantic_score": round(semantic_score, 1),
            "skill_score": round(skill_score, 1),
            "fit_label": fit_label,
            "fit_probabilities": {
                self.fit_classes[i]: round(float(probs[i] * 100.0), 1) for i in range(len(self.fit_classes))
            },
            "predicted_role": top_roles[0][0],
            "top_roles": top_roles,
            "matched_skills": matched,
            "missing_skills": missing,
        }

    def evaluate_pdf(self, pdf_path: str, job_description: str) -> Dict:
        return self.evaluate(extract_text_from_pdf(pdf_path), job_description)
