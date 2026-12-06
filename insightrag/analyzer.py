"""Safe, query-aware Pandas Data Analysis & Plotly Visualization Engine."""

from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from insightrag.ingestion import detect_numeric_anomalies
from insightrag.models import AnalysisResult


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add safe derived business KPI columns when standard columns are present."""
    enriched = df.copy()
    cols_lower = {c.lower(): c for c in enriched.columns}

    if "revenue" in cols_lower and "cost" in cols_lower and "gross_margin_pct" not in cols_lower:
        rev = pd.to_numeric(enriched[cols_lower["revenue"]], errors="coerce")
        cost = pd.to_numeric(enriched[cols_lower["cost"]], errors="coerce")
        enriched["gross_margin_pct"] = np.where(rev > 0, ((rev - cost) / rev) * 100.0, np.nan).round(2)

    if (
        "revenue" in cols_lower
        and "marketing_spend" in cols_lower
        and "marketing_efficiency" not in cols_lower
    ):
        rev = pd.to_numeric(enriched[cols_lower["revenue"]], errors="coerce")
        mkt = pd.to_numeric(enriched[cols_lower["marketing_spend"]], errors="coerce")
        enriched["marketing_efficiency"] = np.where(mkt > 0, rev / mkt, np.nan).round(2)

    return enriched


def _select_target_table(query: str, tables: dict[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    """Select the table most relevant to the query, defaulting to the first table."""
    q_lower = query.lower()
    for name, df in tables.items():
        stem = name.rsplit(".", 1)[0].lower()
        if name.lower() in q_lower or stem in q_lower:
            return name, df

    best_name = next(iter(tables))
    best_score = -1
    q_tokens = set(re.findall(r"[a-z0-9_]+", q_lower))
    for name, df in tables.items():
        col_tokens = set(re.findall(r"[a-z0-9_]+", " ".join(df.columns).lower()))
        overlap = len(q_tokens & col_tokens)
        if overlap > best_score:
            best_score = overlap
            best_name = name

    return best_name, tables[best_name]


def _match_column(query: str, candidates: list[str], synonyms: dict[str, list[str]]) -> Optional[str]:
    """Match a column name mentioned directly or via common aliases in the query."""
    q_lower = query.lower()
    for col in candidates:
        col_clean = col.lower().replace("_", " ")
        if col.lower() in q_lower or col_clean in q_lower:
            return col

    for col in candidates:
        aliases = synonyms.get(col.lower(), [])
        if any(alias in q_lower for alias in aliases):
            return col
    return None


def _extract_filters(query: str, df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[Any]]:
    """Extract categorical value filters directly mentioned in the query."""
    q_lower = query.lower()
    filters: dict[str, list[Any]] = {}
    for col in cat_cols:
        unique_vals = df[col].dropna().unique().tolist()
        if len(unique_vals) > 30:
            continue
        matched = [v for v in unique_vals if str(v).lower() in q_lower]
        if matched and len(matched) < len(unique_vals):
            filters[col] = matched
    return filters


def _detect_operation(query: str) -> str:
    """Infer the analytical operation from query keywords."""
    q_lower = query.lower()
    if any(w in q_lower for w in ("correlat", "relationship", "impact of", "vs ")):
        return "correlation"
    if any(w in q_lower for w in ("anomal", "outlier", "spike", "drop", "unusual", "why did")):
        return "anomalies"
    if any(w in q_lower for w in ("trend", "quarter", "over time", "monthly", "growth", "trajectory")):
        return "trend"
    return "aggregate"


_METRIC_SYNONYMS: dict[str, list[str]] = {
    "revenue": ["sales", "income", "turnover", "earnings"],
    "churn_rate_pct": ["churn", "attrition", "retention"],
    "nps_score": ["nps", "satisfaction", "promoter"],
    "gross_margin_pct": ["margin", "profitability", "profit"],
    "marketing_efficiency": ["roi", "mer", "efficiency", "roas"],
    "marketing_spend": ["marketing", "ad spend", "spend"],
    "units_sold": ["units", "volume", "quantity"],
    "new_customers": ["customers", "signups", "acquisitions"],
}

_DIM_SYNONYMS: dict[str, list[str]] = {
    "region": ["geography", "country", "area", "regional"],
    "segment": ["tier", "customer type", "market"],
    "category": ["product", "line"],
    "quarter": ["time", "period", "q1", "q2", "q3", "q4"],
}


class DataAnalyzer:
    """Executes safe analytical queries and generates Plotly visualizations."""

    def analyze_query(
        self,
        query: str,
        tables: dict[str, pd.DataFrame],
        plan: Optional[dict[str, Any]] = None,
    ) -> Optional[AnalysisResult]:
        """Run query-driven analysis on loaded tables and produce a summary + Plotly chart."""
        if not tables:
            return None

        table_name, raw_df = _select_target_table(query, tables)
        if plan and plan.get("table_name") in tables:
            table_name = plan["table_name"]
            raw_df = tables[table_name]

        df = enrich_dataframe(raw_df)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in df.columns if c not in numeric_cols]
        if not numeric_cols:
            return AnalysisResult(
                table_name=table_name,
                summary_text=f"Table '{table_name}' has {len(df)} rows and no numeric columns.",
            )

        operation = (plan or {}).get("operation") or _detect_operation(query)
        metric = self._resolve_metric(query, numeric_cols, plan)
        group_by = self._resolve_group_by(query, cat_cols, operation, plan)
        filters = self._resolve_filters(query, df, cat_cols, plan)

        filtered_df = df.copy()
        for col, vals in filters.items():
            filtered_df = filtered_df[filtered_df[col].isin(vals)]
        if filtered_df.empty:
            filtered_df = df.copy()
            filters = {}

        if operation == "correlation" and len(numeric_cols) >= 2:
            return self._run_correlation(table_name, filtered_df, numeric_cols, filters)

        if operation == "anomalies":
            return self._run_anomaly_analysis(
                table_name, df, filtered_df, metric, group_by, filters
            )

        if operation == "trend":
            time_col = self._find_time_column(cat_cols) or group_by
            return self._run_trend_analysis(
                table_name, filtered_df, metric, time_col, group_by, filters
            )

        return self._run_aggregation(table_name, filtered_df, metric, group_by, filters)

    def _resolve_metric(
        self, query: str, numeric_cols: list[str], plan: Optional[dict[str, Any]]
    ) -> str:
        if plan and plan.get("metric") in numeric_cols:
            return plan["metric"]
        matched = _match_column(query, numeric_cols, _METRIC_SYNONYMS)
        if matched:
            return matched
        for preferred in ("revenue", "churn_rate_pct", "nps_score", "gross_margin_pct"):
            if preferred in numeric_cols:
                return preferred
        return numeric_cols[0]

    def _resolve_group_by(
        self,
        query: str,
        cat_cols: list[str],
        operation: str,
        plan: Optional[dict[str, Any]],
    ) -> Optional[str]:
        if plan and plan.get("group_by") in cat_cols:
            return plan["group_by"]
        matched = _match_column(query, cat_cols, _DIM_SYNONYMS)
        if matched:
            return matched
        if operation == "trend":
            time_col = self._find_time_column(cat_cols)
            if time_col:
                return time_col
        return cat_cols[0] if cat_cols else None

    def _resolve_filters(
        self,
        query: str,
        df: pd.DataFrame,
        cat_cols: list[str],
        plan: Optional[dict[str, Any]],
    ) -> dict[str, list[Any]]:
        filters = _extract_filters(query, df, cat_cols)
        if plan and isinstance(plan.get("filters"), dict):
            for col, val in plan["filters"].items():
                if col in cat_cols:
                    vals = val if isinstance(val, list) else [val]
                    valid = [v for v in vals if v in set(df[col].dropna().unique())]
                    if valid:
                        filters[col] = valid
        return filters

    @staticmethod
    def _find_time_column(cat_cols: list[str]) -> Optional[str]:
        for col in cat_cols:
            if any(k in col.lower() for k in ("quarter", "date", "month", "year", "week", "period")):
                return col
        return None

    @staticmethod
    def _agg_func_for_metric(metric: str) -> str:
        """Use mean for rates/scores/ratios, sum for additive quantities."""
        if any(k in metric.lower() for k in ("pct", "rate", "nps", "score", "margin", "efficiency", "avg")):
            return "mean"
        return "sum"

    def _run_aggregation(
        self,
        table_name: str,
        df: pd.DataFrame,
        metric: str,
        group_by: Optional[str],
        filters: dict[str, list[Any]],
    ) -> AnalysisResult:
        agg_fn = self._agg_func_for_metric(metric)
        overall_val = float(getattr(df[metric], agg_fn)())
        metrics_computed = {
            "rows_matched": int(len(df)),
            "metric": metric,
            f"overall_{agg_fn}": round(overall_val, 2),
            "filters_applied": filters,
        }

        if group_by:
            grouped = (
                df.groupby(group_by, dropna=False)[metric]
                .agg(["sum", "mean", "min", "max", "count"])
                .reset_index()
                .round(2)
            )
            grouped = grouped.sort_values(by=agg_fn, ascending=False)
            records = grouped.to_dict(orient="records")

            title = f"{metric.replace('_', ' ').title()} ({agg_fn}) by {group_by.title()}"
            fig = px.bar(
                grouped,
                x=group_by,
                y=agg_fn,
                color=agg_fn,
                color_continuous_scale="Tealgrn",
                title=title,
                text_auto=".2s",
            )
            fig.update_layout(template="plotly_dark", height=380, margin=dict(l=20, r=20, t=48, b=20))

            top_row = records[0] if records else {}
            summary_lines = [
                f"Table '{table_name}' ({len(df)} matching rows; filters={filters or 'none'}):",
                f"- Overall {metric} ({agg_fn}): {overall_val:,.2f}",
            ]
            if top_row:
                summary_lines.append(
                    f"- Highest {group_by}: {top_row[group_by]} ({agg_fn}={top_row[agg_fn]:,.2f})"
                )
            for row in records[:6]:
                summary_lines.append(
                    f"  * {row[group_by]}: {agg_fn}={row[agg_fn]:,.2f} (sum={row['sum']:,.2f}, avg={row['mean']:,.2f})"
                )

            return AnalysisResult(
                table_name=table_name,
                summary_text="\n".join(summary_lines),
                metrics_computed=metrics_computed,
                result_records=records,
                figure=fig,
                chart_title=title,
                anomalies=detect_numeric_anomalies(df),
            )

        return AnalysisResult(
            table_name=table_name,
            summary_text=f"Overall {metric} ({agg_fn}) in '{table_name}': {overall_val:,.2f}",
            metrics_computed=metrics_computed,
            anomalies=detect_numeric_anomalies(df),
        )

    def _run_trend_analysis(
        self,
        table_name: str,
        df: pd.DataFrame,
        metric: str,
        time_col: Optional[str],
        group_by: Optional[str],
        filters: dict[str, list[Any]],
    ) -> AnalysisResult:
        agg_fn = self._agg_func_for_metric(metric)
        if not time_col:
            return self._run_aggregation(table_name, df, metric, group_by, filters)

        color_col = group_by if (group_by and group_by != time_col) else None
        if color_col and df[color_col].nunique() <= 8:
            grouped = (
                df.groupby([time_col, color_col], dropna=False)[metric]
                .agg(agg_fn)
                .reset_index()
                .round(2)
            )
            title = f"{metric.replace('_', ' ').title()} Trend over {time_col.title()} by {color_col.title()}"
            fig = px.line(grouped, x=time_col, y=metric, color=color_col, markers=True, title=title)
        else:
            grouped = df.groupby(time_col, dropna=False)[metric].agg(agg_fn).reset_index().round(2)
            title = f"{metric.replace('_', ' ').title()} Trend over {time_col.title()}"
            fig = px.line(grouped, x=time_col, y=metric, markers=True, title=title)

        fig.update_layout(template="plotly_dark", height=380, margin=dict(l=20, r=20, t=48, b=20))
        records = grouped.to_dict(orient="records")

        period_totals = df.groupby(time_col)[metric].agg(agg_fn).round(2)
        summary_lines = [
            f"Trend analysis on '{table_name}' ({len(df)} rows, filters={filters or 'none'}):",
            *[f"- {period}: {metric} ({agg_fn}) = {val:,.2f}" for period, val in period_totals.items()],
        ]
        if len(period_totals) >= 2:
            first_v, last_v = float(period_totals.iloc[0]), float(period_totals.iloc[-1])
            delta_pct = ((last_v - first_v) / abs(first_v) * 100.0) if first_v != 0 else 0.0
            summary_lines.append(
                f"- Net change ({period_totals.index[0]} -> {period_totals.index[-1]}): {delta_pct:+.1f}%"
            )

        return AnalysisResult(
            table_name=table_name,
            summary_text="\n".join(summary_lines),
            metrics_computed={"metric": metric, "time_column": time_col, "filters_applied": filters},
            result_records=records,
            figure=fig,
            chart_title=title,
            anomalies=detect_numeric_anomalies(df),
        )

    def _run_anomaly_analysis(
        self,
        table_name: str,
        full_df: pd.DataFrame,
        filtered_df: pd.DataFrame,
        metric: str,
        group_by: Optional[str],
        filters: dict[str, list[Any]],
    ) -> AnalysisResult:
        anomalies = detect_numeric_anomalies(full_df, z_threshold=1.8)
        time_col = self._find_time_column([c for c in full_df.columns if c not in full_df.select_dtypes(include=[np.number]).columns])

        # Build visual focused on filtered subset or full trend
        target_df = filtered_df if len(filtered_df) >= 2 else full_df
        agg_fn = self._agg_func_for_metric(metric)

        if time_col:
            grouped = target_df.groupby(time_col)[metric].agg(agg_fn).reset_index().round(2)
            title = f"Anomaly & Trajectory View: {metric.replace('_', ' ').title()}"
            fig = px.line(grouped, x=time_col, y=metric, markers=True, title=title)
        elif group_by:
            grouped = target_df.groupby(group_by)[metric].agg(agg_fn).reset_index().round(2)
            title = f"Anomaly View: {metric.replace('_', ' ').title()} by {group_by}"
            fig = px.bar(grouped, x=group_by, y=metric, title=title)
        else:
            grouped = target_df[[metric]].reset_index()
            title = f"Distribution of {metric}"
            fig = px.histogram(target_df, x=metric, title=title)

        fig.update_layout(template="plotly_dark", height=380, margin=dict(l=20, r=20, t=48, b=20))

        lines = [
            f"Anomaly & Segment Inspection on '{table_name}' (filters={filters or 'none'}):",
            f"- Filtered subset rows={len(filtered_df)}, {metric} ({agg_fn})={getattr(filtered_df[metric], agg_fn)():,.2f} "
            f"vs dataset overall={getattr(full_df[metric], agg_fn)():,.2f}",
        ]
        if anomalies:
            lines.append("- Detected outliers (|z| >= 1.8):")
            for item in anomalies[:6]:
                lines.append(
                    f"  * {item['column']}={item['value']} ({item['direction']}, z={item['z_score']}) [{item['context']}]"
                )

        return AnalysisResult(
            table_name=table_name,
            summary_text="\n".join(lines),
            metrics_computed={"metric": metric, "anomaly_count": len(anomalies), "filters_applied": filters},
            result_records=grouped.to_dict(orient="records"),
            figure=fig,
            chart_title=title,
            anomalies=anomalies,
        )

    def _run_correlation(
        self,
        table_name: str,
        df: pd.DataFrame,
        numeric_cols: list[str],
        filters: dict[str, list[Any]],
    ) -> AnalysisResult:
        corr = df[numeric_cols].corr().round(2)
        title = f"Correlation Matrix ({table_name})"
        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=title,
        )
        fig.update_layout(template="plotly_dark", height=400, margin=dict(l=20, r=20, t=48, b=20))

        pairs: list[tuple[str, str, float]] = []
        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i + 1 :]:
                val = corr.loc[col_a, col_b]
                if pd.notna(val):
                    pairs.append((col_a, col_b, float(val)))
        pairs.sort(key=lambda item: abs(item[2]), reverse=True)

        lines = [f"Correlation analysis on '{table_name}' (filters={filters or 'none'}):"]
        for a, b, r in pairs[:6]:
            lines.append(f"- {a} vs {b}: r = {r:+.2f}")

        return AnalysisResult(
            table_name=table_name,
            summary_text="\n".join(lines),
            metrics_computed={"top_correlations": pairs[:5]},
            result_records=corr.reset_index().to_dict(orient="records"),
            figure=fig,
            chart_title=title,
            anomalies=detect_numeric_anomalies(df),
        )

    @staticmethod
    def build_overview_figures(df: pd.DataFrame, table_name: str) -> list[go.Figure]:
        """Build automatic dashboard charts for the Data Explorer tab."""
        enriched = enrich_dataframe(df)
        numeric_cols = enriched.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in enriched.columns if c not in numeric_cols]
        figures: list[go.Figure] = []

        if not numeric_cols:
            return figures

        primary_metric = "revenue" if "revenue" in numeric_cols else numeric_cols[0]
        time_col = DataAnalyzer._find_time_column(cat_cols)
        dim_col = next((c for c in cat_cols if c != time_col), None)

        if time_col:
            if dim_col and enriched[dim_col].nunique() <= 8:
                trend_df = enriched.groupby([time_col, dim_col])[primary_metric].sum().reset_index()
                fig = px.line(
                    trend_df,
                    x=time_col,
                    y=primary_metric,
                    color=dim_col,
                    markers=True,
                    title=f"{primary_metric.replace('_', ' ').title()} by {time_col.title()} & {dim_col.title()}",
                )
            else:
                trend_df = enriched.groupby(time_col)[primary_metric].sum().reset_index()
                fig = px.line(
                    trend_df,
                    x=time_col,
                    y=primary_metric,
                    markers=True,
                    title=f"{primary_metric.replace('_', ' ').title()} over {time_col.title()}",
                )
            fig.update_layout(template="plotly_dark", height=340, margin=dict(l=20, r=20, t=44, b=20))
            figures.append(fig)

        if dim_col:
            bar_df = (
                enriched.groupby(dim_col)[primary_metric]
                .sum()
                .reset_index()
                .sort_values(primary_metric, ascending=False)
                .head(12)
            )
            fig2 = px.bar(
                bar_df,
                x=dim_col,
                y=primary_metric,
                color=primary_metric,
                color_continuous_scale="Viridis",
                title=f"Total {primary_metric.replace('_', ' ').title()} by {dim_col.title()}",
            )
            fig2.update_layout(template="plotly_dark", height=340, margin=dict(l=20, r=20, t=44, b=20))
            figures.append(fig2)

        return figures
