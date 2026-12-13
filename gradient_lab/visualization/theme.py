"""Shared neutral dark-mode scientific Plotly theme and layout helpers."""

from __future__ import annotations

import plotly.graph_objects as go

from gradient_lab.config import PALETTE

COLOR_SEQUENCE: tuple[str, ...] = (
    PALETTE.accent_primary,
    PALETTE.accent_success,
    PALETTE.accent_warning,
    "#A855F7",
    PALETTE.accent_secondary,
    "#F43F5E",
    "#84CC16",
    "#E4E4E7",
)


def apply_scientific_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 420,
    show_legend: bool = True,
) -> go.Figure:
    """Apply consistent neutral graphite software styling to a Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "font": {
                "size": 13,
                "color": PALETTE.text_primary,
                "family": "IBM Plex Mono, monospace",
            },
            "x": 0.01,
            "xanchor": "left",
        },
        template="plotly_dark",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(10, 12, 18, 0.58)",
        font={
            "color": PALETTE.text_secondary,
            "size": 11.5,
            "family": "IBM Plex Mono, monospace",
        },
        height=height,
        margin={"l": 54, "r": 20, "t": 46, "b": 44},
        showlegend=show_legend,
        legend={
            "bgcolor": "rgba(17, 17, 20, 0.85)",
            "bordercolor": PALETTE.border,
            "borderwidth": 1,
            "font": {"size": 11, "color": PALETTE.text_secondary},
        },
        hovermode="closest",
        hoverlabel={
            "bgcolor": PALETTE.surface_elevated,
            "bordercolor": PALETTE.border,
            "font": {"color": PALETTE.text_primary, "family": "JetBrains Mono, monospace", "size": 11},
        },
    )

    axis_style = {
        "gridcolor": "rgba(255, 255, 255, 0.06)",
        "zerolinecolor": "rgba(255, 255, 255, 0.12)",
        "linecolor": PALETTE.border,
        "linewidth": 1,
        "mirror": True,
        "tickfont": {"size": 10.5, "color": PALETTE.text_muted, "family": "IBM Plex Mono, monospace"},
        "title_font": {"size": 11, "color": PALETTE.text_secondary, "family": "IBM Plex Mono, monospace"},
    }
    if xaxis_title is not None:
        fig.update_xaxes(title_text=xaxis_title, **axis_style)
    else:
        fig.update_xaxes(**axis_style)
    if yaxis_title is not None:
        fig.update_yaxes(title_text=yaxis_title, **axis_style)
    else:
        fig.update_yaxes(**axis_style)

    return fig
