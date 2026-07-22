import os
import json
from datetime import datetime
from typing import Dict, Any, List
from backend.app.core.config import settings

class ReportService:
    @staticmethod
    def generate_report(
        output_filename: str,
        project_name: str,
        dataset_summary: Dict[str, Any],
        preprocess_summary: Dict[str, Any],
        training_summary: Dict[str, Any],
        ai_insights: Dict[str, Any]
    ) -> str:
        """
        Generates a summary report. If ReportLab is installed, builds a PDF.
        Otherwise, writes a formatted Markdown and HTML report.
        """
        output_filepath = os.path.join(settings.REPORT_DIR, output_filename)

        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            
            doc = SimpleDocTemplate(output_filepath, pagesize=letter)
            styles = getSampleStyleSheet()
            
            # Custom styled sheets
            title_style = ParagraphStyle(
                'ReportTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor("#4f46e5"),
                spaceAfter=15
            )
            h1_style = ParagraphStyle(
                'ReportH1',
                parent=styles['Heading2'],
                fontSize=16,
                textColor=colors.HexColor("#1e1b4b"),
                spaceBefore=12,
                spaceAfter=6
            )
            body_style = ParagraphStyle(
                'ReportBody',
                parent=styles['Normal'],
                fontSize=10,
                textColor=colors.HexColor("#374151"),
                spaceAfter=8
            )

            story = []

            # 1. Header
            story.append(Paragraph(f"AutoML Studio - Executive Summary Report", title_style))
            story.append(Paragraph(f"Project: {project_name} | Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
            story.append(Spacer(1, 15))

            # 2. Dataset Summary
            story.append(Paragraph("1. Dataset Profiling Summary", h1_style))
            story.append(Paragraph(f"<b>Filename:</b> {dataset_summary.get('filename', 'Unknown')}", body_style))
            story.append(Paragraph(f"<b>Rows:</b> {dataset_summary.get('rows', 0)} | <b>Columns:</b> {dataset_summary.get('columns', 0)}", body_style))
            story.append(Paragraph(f"<b>Dataset Health Score:</b> {dataset_summary.get('health', {}).get('score', 100.0)}%", body_style))
            
            # 3. Preprocessing details
            story.append(Paragraph("2. Preprocessing Configurations", h1_style))
            story.append(Paragraph(f"<b>Initial Shape:</b> {preprocess_summary.get('initial_shape', 'N/A')} | <b>Processed Shape:</b> {preprocess_summary.get('final_shape', 'N/A')}", body_style))
            story.append(Paragraph(f"<b>Imputation:</b> {preprocess_summary.get('imputed_nulls')} | <b>Outliers Filtered:</b> {preprocess_summary.get('removed_outliers')}", body_style))
            story.append(Paragraph(f"<b>Scaling applied:</b> {preprocess_summary.get('scaled_features')}", body_style))
            
            # 4. Model Training Results Table
            story.append(Paragraph("3. Model Optimization Performance", h1_style))
            story.append(Paragraph(f"<b>Winning Model:</b> {training_summary.get('winner_name')}", body_style))
            
            model_data = [["Model Name", "Primary Metric Score"]]
            for res in training_summary.get("results", []):
                model_data.append([res.get("model_name"), f"{res.get('primary_score', 0.0):.4f}"])
            
            t = Table(model_data, colWidths=[200, 150])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#4f46e5")),
                ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('BOTTOMPADDING', (0,0), (-1,0), 6),
                ('GRID', (0,0), (-1,-1), 1, colors.HexColor("#e5e7eb")),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f9fafb")]),
            ]))
            story.append(t)
            story.append(Spacer(1, 15))

            # 5. AI Business Insights
            story.append(Paragraph("4. AI-Generated Business Insights", h1_style))
            story.append(Paragraph(f"<b>Summary:</b> {ai_insights.get('summary', '')}", body_style))
            
            story.append(Paragraph("<b>Recommendations:</b>", body_style))
            for rec in ai_insights.get("recommendations", []):
                story.append(Paragraph(f"- {rec}", body_style))
                
            story.append(Paragraph("<b>Warnings:</b>", body_style))
            for warn in ai_insights.get("warnings", []):
                story.append(Paragraph(f"- {warn}", body_style))
                
            story.append(Paragraph("<b>Suggested Next Steps:</b>", body_style))
            for step in ai_insights.get("next_steps", []):
                story.append(Paragraph(f"- {step}", body_style))

            doc.build(story)
            return output_filepath

        except Exception as e:
            # HTML/Markdown Fallback
            html_content = f"""
            <html>
            <head><title>AutoML Studio Report</title></head>
            <body>
            <h1>AutoML Studio Report - {project_name}</h1>
            <p>Generated: {datetime.now().isoformat()}</p>
            
            <h2>Dataset Summary</h2>
            <p>Rows: {dataset_summary.get('rows')} | Cols: {dataset_summary.get('columns')}</p>
            <p>Health Score: {dataset_summary.get('health', {}).get('score')}%</p>
            
            <h2>Preprocessing Summary</h2>
            <p>Scaling: {preprocess_summary.get('scaled_features')} | Imputation: {preprocess_summary.get('imputed_nulls')}</p>
            
            <h2>Winner Model</h2>
            <p>Winner Name: {training_summary.get('winner_name')}</p>
            
            <h2>AI Insights</h2>
            <p>{ai_insights.get('summary')}</p>
            </body>
            </html>
            """
            with open(output_filepath, "w") as f:
                f.write(html_content)
            return output_filepath
