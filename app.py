import dash
import pandas as pd
import numpy as np
import warnings
import io, base64
from sklearn.preprocessing import MinMaxScaler
import plotly.express as px
import plotly.graph_objects as go
from dash import dcc, html
from dash.dependencies import Input, Output, State
import networkx as nx
from scipy.stats import spearmanr

# ============================================================
# Fix de warnings
# ============================================================
warnings.filterwarnings("ignore")

# ============================================================
# Función TOPSIS
# ============================================================
def topsis_from_weighted_matrix(weighted_matrix):
    ideal_best = np.max(weighted_matrix, axis=0)
    ideal_worst = np.min(weighted_matrix, axis=0)
    distances_best = np.linalg.norm(weighted_matrix - ideal_best, axis=1)
    distances_worst = np.linalg.norm(weighted_matrix - ideal_worst, axis=1)
    return distances_worst / (distances_best + distances_worst + 1e-9)

# ============================================================
# Funciones de dominancia
# ============================================================
def compute_dominance(matrix, alt_names):
    dominance_relations = []
    n_alts = matrix.shape[0]
    for i in range(n_alts):
        for j in range(n_alts):
            if i != j:
                if np.all(matrix[i] >= matrix[j]) and np.any(matrix[i] > matrix[j]):
                    dominance_relations.append((alt_names[i], alt_names[j]))
    return dominance_relations

def compute_pareto_fronts(matrix, alt_names):
    remaining = set(range(matrix.shape[0]))
    fronts = []
    while remaining:
        front = []
        for i in list(remaining):
            dominated = False
            for j in list(remaining):
                if i != j and np.all(matrix[j] >= matrix[i]) and np.any(matrix[j] > matrix[i]):
                    dominated = True
                    break
            if not dominated:
                front.append(i)
        fronts.append([alt_names[i] for i in front])
        remaining -= set(front)
    return fronts

def plot_dominance_graph(dominance_relations, alt_names, pareto_fronts):
    G = nx.DiGraph()
    G.add_nodes_from(alt_names)
    G.add_edges_from(dominance_relations)

    # Clasificación de nodos
    dominated = {b for (_, b) in dominance_relations}
    dominants = {a for (a, _) in dominance_relations}
    neutrals = set(alt_names) - dominants - dominated

    node_colors = []
    for node in G.nodes():
        if node in dominants and node not in dominated:
            node_colors.append("green")   # Dominante
        elif node in dominated and node not in dominants:
            node_colors.append("red")     # Dominada
        elif node in dominants and node in dominated:
            node_colors.append("orange")  # Mixta
        else:
            node_colors.append("gray")    # Neutra

    pos = nx.spring_layout(G, seed=42)

    # Aristas
    edge_x, edge_y = [], []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1, color="black"),
        hoverinfo="none",
        mode="lines"
    )

    # Nodos
    node_x, node_y, text = [], [], []
    for i, node in enumerate(G.nodes()):
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        text.append(node)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=text,
        textposition="top center",
        hoverinfo="text",
        marker=dict(
            color=node_colors,
            size=30,
            line=dict(width=2, color="black")
        )
    )

    # Leyenda
    legend_trace = [
        go.Scatter(x=[None], y=[None], mode="markers",
                   marker=dict(size=20, color="green"), name="Dominante"),
        go.Scatter(x=[None], y=[None], mode="markers",
                   marker=dict(size=20, color="red"), name="Dominada"),
        go.Scatter(x=[None], y=[None], mode="markers",
                   marker=dict(size=20, color="orange"), name="Mixta"),
        go.Scatter(x=[None], y=[None], mode="markers",
                   marker=dict(size=20, color="gray"), name="Neutra"),
    ]

    fig = go.Figure(data=[edge_trace, node_trace] + legend_trace,
                    layout=go.Layout(
                        title="Relaciones de Dominancia y Frentes de Pareto",
                        title_x=0.5,
                        showlegend=True,
                        hovermode="closest",
                        margin=dict(b=20, l=20, r=20, t=40),
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                    ))
    return fig

# ============================================================
# Función para leer archivo cargado
# ============================================================
def parse_contents(contents, filename):
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    try:
        if 'csv' in filename:
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
            return df, None
        elif 'xls' in filename:
            alts_df = pd.read_excel(io.BytesIO(decoded), sheet_name='Alternativas', index_col=0)
            weights_df = pd.read_excel(io.BytesIO(decoded), sheet_name='Pesos')
            return alts_df, weights_df
    except Exception as e:
        return None, str(e)

# ============================================================
# App Dash
# ============================================================
external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']
app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
server = app.server

app.layout = html.Div([
    html.Label("Paso 4 de SALVO Cálculos, evaluación y recomendaciones de solución",
               style={'fontSize': 20, 'text-align': 'center',
                      'color': '#1A5276', "font-weight": "bold"}),

    html.Div([
        dcc.Upload(
            id='upload-data',
            children=html.Div([
                'Cargar archivo:  ',
                html.A('seleccione el archivo')
            ]),
            style={
                'width': '98%',
                'height': '30px',
                'lineHeight': '30px',
                'borderWidth': '1px',
                'borderStyle': 'dashed',
                'borderRadius': '5px',
                'textAlign': 'center',
                'margin': '10px',
                'color': '#1F618D',
                'fontSize': 18
            },
            multiple=False
        ),
        html.Div(id='output-datatable'),
    ]),

    html.Br(),
    html.Label("Herramienta de análisis",
               style={'fontSize': 20, 'text-align': 'left',
                      'color': '#1A5276', "font-weight": "bold"}),

    dcc.RadioItems(
        id='tipo_grafico',
        options=[{'label': i, 'value': i} for i in [
            'Resultados TOPSIS y análisis de monte carlo',
            'Resultados TOPSIS - gráfica de radar',
            'Análisis de sensibilidad extrema por peso',
            'Heatmap de pesos ajustados',
            'Análisis de Correlación entre Criterios y Resultado',
            'Análisis de dominancia'
        ]],
        value='Resultados TOPSIS y análisis de monte carlo',
        labelStyle={'display': 'block'}
    ),

    html.Br(),
    dcc.Graph(id='grafica'),
    html.Label(id='container1', style={'fontSize': 14, 'color': '#1A5276'}),
    html.Label(id='container2', style={'fontSize': 14, 'color': '#1A5276'}),
])

# ============================================================
# Callback principal
# ============================================================
@app.callback(
    Output('grafica', 'figure'),
    Output('container1', 'children'),
    Output('container2', 'children'),
    Input('tipo_grafico', 'value'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_graph(tipo_grafico, contents, filename):
    if contents is None:
        return go.Figure().add_annotation(text="Cargue un archivo primero", x=0.5, y=0.5, showarrow=False), "", ""

    alts_df, weights_df = parse_contents(contents, filename)
    if weights_df is None:
        return go.Figure().add_annotation(text="Error en archivo", x=0.5, y=0.5, showarrow=False), "Error", ""

    weights = weights_df["Peso"].values
    benefit_flags = weights_df["Beneficio (1=beneficio, 0=costo)"].astype(bool).values
    criteria_names = weights_df["Criterio"].tolist()
    alt_names = alts_df.index.tolist()

    scaler = MinMaxScaler()
    norm_matrix = scaler.fit_transform(alts_df.values)
    for i, is_benefit in enumerate(benefit_flags):
        if not is_benefit:
            norm_matrix[:, i] = 1 - norm_matrix[:, i]

###########################################################################

    if tipo_grafico == "Resultados TOPSIS y análisis de monte carlo":
        np.random.seed(42)
        n_simulations, noise_level = 1000, 0.05
        scores_stack = []

        for _ in range(n_simulations):
            noise = np.random.normal(0, noise_level, size=norm_matrix.shape)
            noisy = np.clip(norm_matrix + noise, 0, 1)
            weighted = noisy * weights
            scores = topsis_from_weighted_matrix(weighted)
            scores_stack.append(scores)

        scores_df = pd.DataFrame(scores_stack, columns=alt_names)

        fig = px.box(scores_df.melt(var_name="Alternativa", value_name="Score"),
                     x="Alternativa", y="Score", color="Alternativa",
                     title="Monte Carlo - Distribución TOPSIS")

        return fig, "Simulación Monte Carlo completada", ""

    elif tipo_grafico == "Resultados TOPSIS - gráfica de radar":

        # === Simulación Monte Carlo ===
        np.random.seed(42)
        n_simulations, noise_level = 1000, 0.05
        scores_stack, noisy_transforms = [], []

        for _ in range(n_simulations):
            noise = np.random.normal(0, noise_level, size=norm_matrix.shape)
            noisy = np.clip(norm_matrix + noise, 0, 1)
            weighted = noisy * weights
            scores = topsis_from_weighted_matrix(weighted)
            scores_stack.append(scores)
            noisy_transforms.append(noisy)

        scores_df = pd.DataFrame(scores_stack, columns=alt_names)
        noisy_transforms = np.array(noisy_transforms)  # shape: (sim, alts, crits)

        # === Radar comparativo por criterios ===
        mean_transform = noisy_transforms.mean(axis=0)  # promedio (alts x crits)
        fig = go.Figure()
        for i, alt in enumerate(alt_names):
            fig.add_trace(go.Scatterpolar(
                r=mean_transform[i, :],
                theta=criteria_names,
                fill="toself",
                name=alt
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1])
            ),
            title="Radar comparativo por criterios",
            showlegend=True
        )

        # === Resumen de resultados ===
        ranking_counts = scores_df.idxmax(axis=1).value_counts(normalize=True) * 100
        summary = pd.DataFrame({
            "Mean Score": scores_df.mean(),
            "Std Score": scores_df.std(),
            "Prob Best (%)": ranking_counts.reindex(alt_names).fillna(0)
        }).round(3)

        resumen_txt = [
            html.H5("Resumen de resultados:"),
            html.Pre(summary.to_string())
        ]

        return fig, resumen_txt, ""

    elif tipo_grafico == "Análisis de sensibilidad extrema por peso":
        def adjust_weights(base_weights, idx, new_value):
            w = base_weights.copy().astype(float)
            others = [i for i in range(len(w)) if i != idx]
            remaining = 1 - new_value
            scale = remaining / w[others].sum()
            w[others] *= scale
            w[idx] = new_value
            return w

        scenarios, scenario_order = {}, []
        for i, crit in enumerate(criteria_names):
            for extreme in [0.05, 0.50]:
                scen_name = f"{crit}={int(extreme*100)}%"
                scenario_order.append(scen_name)
                new_w = adjust_weights(weights, i, extreme)
                weighted = norm_matrix * new_w
                scores = topsis_from_weighted_matrix(weighted)
                scenarios[scen_name] = scores

        scores_df = pd.DataFrame(scenarios, index=alt_names)
        scores_long = scores_df.reset_index().melt(
            id_vars="index", var_name="Escenario", value_name="Puntuación"
        ).rename(columns={"index": "Alternativa"})

        fig = px.line(scores_long, x="Escenario", y="Puntuación",
                      color="Alternativa", markers=True,
                      category_orders={"Escenario": scenario_order},
                      title="Sensibilidad extrema - Línea + Marcadores")

        return fig, "Sensibilidad completada", ""

    elif tipo_grafico == "Heatmap de pesos ajustados":
        def adjust_weights(base_weights, idx, new_value):
            w = base_weights.copy().astype(float)
            others = [i for i in range(len(w)) if i != idx]
            remaining = 1 - new_value
            scale = remaining / w[others].sum()
            w[others] *= scale
            w[idx] = new_value
            return w

        weights_dict, scenario_order = {}, []
        for i, crit in enumerate(criteria_names):
            for extreme in [0.05, 0.50]:
                scen_name = f"{crit}={int(extreme*100)}%"
                scenario_order.append(scen_name)
                new_w = adjust_weights(weights, i, extreme)
                weights_dict[scen_name] = new_w

        weights_table = pd.DataFrame(weights_dict, index=criteria_names)
        fig = go.Figure(data=go.Heatmap(
            z=weights_table.values, x=weights_table.columns, y=weights_table.index,
            colorscale="YlOrRd", text=weights_table.round(2).astype(str),
            texttemplate="%{text}", colorbar=dict(title="Peso")
        ))
        fig.update_layout(title="Heatmap de Pesos Ajustados", height=600)

        return fig, "Heatmap generado", ""

    elif tipo_grafico == "Análisis de Correlación entre Criterios y Resultado":
        scores_stack, noisy_transforms = [], []
        np.random.seed(42)
        n_simulations, noise_level = 1000, 0.05

        for _ in range(n_simulations):
            noise = np.random.normal(0, noise_level, size=norm_matrix.shape)
            noisy = np.clip(norm_matrix + noise, 0, 1)
            weighted = noisy * weights
            scores = topsis_from_weighted_matrix(weighted)
            scores_stack.append(scores)
            noisy_transforms.append(noisy)

        scores_stack = np.array(scores_stack)
        noisy_transforms = np.array(noisy_transforms)

        n_alts, n_crit = noisy_transforms.shape[1], noisy_transforms.shape[2]
        spearman_rho = pd.DataFrame(index=alt_names, columns=criteria_names)
        for a in range(n_alts):
            for c in range(n_crit):
                crit_vals = noisy_transforms[:, a, c]
                alt_scores = scores_stack[:, a]
                spearman_rho.iloc[a, c] = spearmanr(crit_vals, alt_scores)[0]

        fig = go.Figure(data=go.Heatmap(
            z=spearman_rho.values.astype(float),
            x=criteria_names, y=alt_names,
            colorscale="RdBu", zmid=0,
            text=spearman_rho.round(2).astype(str),
            texttemplate="%{text}"
        ))
        fig.update_layout(title="Correlación Spearman")

        return fig, "Correlación Spearman calculada", ""

    elif tipo_grafico == "Análisis de dominancia":
        mean_transform = norm_matrix * weights
        dominance_relations = compute_dominance(mean_transform, alt_names)
        pareto_fronts = compute_pareto_fronts(mean_transform, alt_names)
        fig = plot_dominance_graph(dominance_relations, alt_names, pareto_fronts)

        # Convertimos las relaciones a texto legible
        relaciones_txt = "Relaciones de dominancia:\n"
        if dominance_relations:
            relaciones_txt += "\n".join([f"{a} domina a {b}" for a, b in dominance_relations])
        else:
            relaciones_txt += "No se encontraron relaciones de dominancia."

        return fig, relaciones_txt, f"Frentes de Pareto: {pareto_fronts}"







    # Aquí iría el mismo bloque de análisis que ya tienes (Resultados TOPSIS, Radar, Sensibilidad, Heatmap, Correlación, Dominancia)
    # (Puedes copiarlo tal cual de tu versión anterior)
##############################################################################

    return go.Figure(), "", ""

# ============================================================
if __name__ == '__main__':
    app.run_server(debug=False, host="0.0.0.0", port=8080)  