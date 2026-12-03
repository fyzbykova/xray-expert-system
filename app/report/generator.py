from datetime import datetime

class ReportGenerator:
    """Шаблонный генератор русскоязычного заключения."""

    TEMPLATE = (
        "Дата исследования: {date}\n\n"
        "Описание: по результатам автоматического анализа рентгенограммы грудной клетки "
        "наиболее вероятными являются следующие находки: {findings}.\n\n"
        "Заключение: {conclusion}.\n\n"
        "Рекомендации: {recommendations}.\n\n"
        "Примечание: результат носит рекомендательный характер и подлежит проверке врачом-рентгенологом."
    )

    def generate_report(self,
                        ranked_hypotheses: list[dict],
                        recommendations: list[str] | None = None) -> str:
        if not ranked_hypotheses:
            findings = "значимых патологических изменений не выявлено"
            conclusion = "без особенностей"
            recs = "плановое наблюдение"
        else:
            findings = "; ".join(
                f"{h['pathology']} (уверенность {h['confidence']:.2f})"
                for h in ranked_hypotheses
            )
            conclusion = f"подозрение на {ranked_hypotheses[0]['pathology']}"
            recs = ", ".join(recommendations or ["консультация врача-рентгенолога"])

        return self.TEMPLATE.format(
            date=datetime.now().strftime("%d.%m.%Y %H:%M"),
            findings=findings,
            conclusion=conclusion,
            recommendations=recs,
        )