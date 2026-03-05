import dash
from dash import dcc, html
import dash_bootstrap_components as dbc

app = dash.Dash(
    __name__,
    use_pages=True,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap",
    ],
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server

# ── SIDEBAR NAV ───────────────────────────────────────────────
NAV_ITEMS = [
    {"icon": "⬡", "label": "Tổng Quan",     "href": "/"},
    {"icon": "◈", "label": "Time Series",   "href": "/timeseries"},
    {"icon": "◉", "label": "So Sánh",       "href": "/compare"},
    {"icon": "◎", "label": "Clustering",    "href": "/clustering"},
    {"icon": "◆", "label": "Dự Đoán ML",   "href": "/prediction"},
]

sidebar = html.Div([
    # Logo / Brand
    html.Div([
        html.Div("COVID", className="brand-title"),
        html.Div("ANALYTICS", className="brand-sub"),
        html.Div("▸ DASHBOARD 2020–2024", className="brand-ver"),
    ], className="sidebar-brand"),

    html.Hr(className="sidebar-divider"),

    # Navigation
    html.Nav([
        dcc.Link(
            html.Div([
                html.Span(item["icon"], className="nav-icon"),
                html.Span(item["label"], className="nav-label"),
            ], className="nav-item"),
            href=item["href"],
            className="nav-link-wrapper",
        )
        for item in NAV_ITEMS
    ], className="sidebar-nav"),

    html.Hr(className="sidebar-divider"),

    # Data source note
    html.Div([
        html.Div("DATA SOURCE", className="source-title"),
        html.Div("Our World in Data", className="source-name"),
        html.Div("owid-covid-data.csv", className="source-file"),
    ], className="sidebar-footer"),

], id="sidebar", className="sidebar")

# ── MAIN LAYOUT ───────────────────────────────────────────────
app.layout = html.Div([
    # Background grid lines (decorative)
    html.Div(className="bg-grid"),

    dcc.Location(id="url"),
    sidebar,

    html.Div([
        dash.page_container,
    ], className="main-content"),

], className="app-wrapper")

if __name__ == "__main__":
    app.run(debug=True, port=8050)
