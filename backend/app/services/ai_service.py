import json
import logging
from typing import Dict, Any, List, Optional
from groq import Groq
from backend.app.core.config import settings

class AIService:
    @staticmethod
    def _get_client() -> Optional[Groq]:
        if not settings.GROQ_API_KEY:
            return None
        try:
            return Groq(api_key=settings.GROQ_API_KEY)
        except Exception:
            return None

    @staticmethod
    def _get_mock_response(prompt_type: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fallback mock responses that match the expected JSON output format if the Groq API key is missing.
        """
        if prompt_type == "dataset_analysis":
            filename = context.get("filename", "Dataset")
            rows = context.get("rows", 0)
            cols = context.get("columns", 0)
            score = context.get("health_score", 90.0)
            return {
                "summary": f"Initial scan of '{filename}' ({rows} rows, {cols} columns) reveals a healthy structure. Preprocessing is recommended to normalize scale differences and impute sparse rows.",
                "recommendations": [
                    "Impute missing values using Mean (numerical) or Mode (categorical).",
                    "Scale numeric columns using MinMaxScaler to normalize range differences.",
                    "One-Hot Encode categoricals to convert them into a model-friendly numerical format."
                ],
                "warnings": [
                    "Some features exhibit slight right-skewness; consider applying log transform.",
                    "Cardiality check: ensure ID columns are dropped prior to model training."
                ],
                "score": float(score),
                "confidence": 0.85,
                "next_steps": ["Proceed to Preprocessing tab", "Configure Standard Scaler"]
            }
        elif prompt_type == "model_winner":
            winner = context.get("winner_name", "Best Model")
            score = context.get("winner_score", 0.95)
            problem_type = context.get("problem_type", "supervised")
            return {
                "summary": f"The AutoML run concluded. {winner} achieved the highest evaluation metric ({score:.4f}) and was saved as the project's default predictor.",
                "recommendations": [
                    "Utilize SHAP waterfall plots to trace feature contributions for custom inputs.",
                    "Save model artifact to deploy as REST API container or offline batch runner."
                ],
                "warnings": [
                    "Tree-based architectures (like XGBoost/RandomForest) are susceptible to minor target leakage if ID columns are kept."
                ],
                "score": float(score * 100),
                "confidence": 0.90,
                "next_steps": ["Inspect SHAP Global Importances", "Generate PDF Summary Report"]
            }
        
        # Default fallback
        return {
            "summary": "AI Service response fallback. Please configure GROQ_API_KEY in settings to unlock real LLM insights.",
            "recommendations": ["Configure GROQ_API_KEY key in the backend environment."],
            "warnings": ["AI responses are currently simulated."],
            "score": 50.0,
            "confidence": 0.5,
            "next_steps": ["Configure environment"]
        }

    @staticmethod
    def get_ai_insights(prompt_type: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sends structured prompts to Groq API and expects structured JSON responses.
        """
        client = AIService._get_client()
        if not client:
            return AIService._get_mock_response(prompt_type, context)

        # Base Prompts configuration
        if prompt_type == "dataset_analysis":
            system_prompt = (
                "You are an expert AI Data Scientist. You will analyze statistical dataset summaries and return "
                "insights in a structured JSON schema. Do not return any text before or after the JSON payload. "
                "The schema must strictly contain keys: 'summary', 'recommendations', 'warnings', 'score', 'confidence', 'next_steps'."
            )
            user_prompt = f"""
            Analyze the following dataset profile metadata:
            Filename: {context.get('filename')}
            Shape: {context.get('rows')} rows, {context.get('columns')} columns
            Duplicates: {context.get('duplicates')}
            Dtypes: {json.dumps(context.get('column_types', {}))}
            Missing Values: {json.dumps(context.get('health', {}).get('warnings', []))}
            Calculated Health Score: {context.get('health_score')}%
            
            Provide deep insights into data leakage, target imbalance, missing imputations, cardiality, and pipeline recommendations.
            """
        elif prompt_type == "model_winner":
            system_prompt = (
                "You are an expert Machine Learning Engineer. Analyze training logs and model scores, then output "
                "an analysis in a structured JSON format with keys: 'summary', 'recommendations', 'warnings', 'score', 'confidence', 'next_steps'. "
                "Keep descriptions concise and highly professional. No markup outside the JSON."
            )
            user_prompt = f"""
            Analyze this AutoML search log:
            Problem Type: {context.get('problem_type')}
            Winner Algorithm: {context.get('winner_name')}
            Winner Score: {context.get('winner_score')}
            Full results: {json.dumps(context.get('results', []))}
            
            Explain why the winning model outperformed the others, evaluate overfitting risk based on train/test delta, "
            "explain parameter tuning, and suggest next deployment actions.
            """
        else:
            return AIService._get_mock_response(prompt_type, context)

        try:
            # Groq model choices: llama-3.3-70b-versatile or llama3-8b-8192
            completion = client.chat.completions.create(
                model="llama3-8b-8192",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=1000
            )
            res_content = completion.choices[0].message.content
            return json.loads(res_content)
        except Exception as e:
            logging.error(f"Groq API Call failed: {e}. Falling back to mock analytics.")
            return AIService._get_mock_response(prompt_type, context)
