import numpy as np

from typing import Literal

from minisom_representation.som_representation import SomRepresentation
from minisom_representation.utils.attribute import extract_attributes


def plot_som_convergence_over_epochs(
        skeleton:SomRepresentation,
        X,
        fit_type:Literal["online", "offline"]="online",
        epoch_step=2,
        epoch_step_from=2,
        epoch_step_to=6,
        te_ceiling=0.1,
        figsize=(10, 3),
        verbose=True,
        show_fig=True
):
    assert epoch_step_from > 1, f"epoch_step_from must be greater than 1 (got {epoch_step_from}), as epoch 1 is evaluated by default."

    epoch_axis = np.r_[1, np.arange(epoch_step_from, (epoch_step_to + 1), epoch_step)]
    epoch_ticks = np.asarray(epoch_axis).tolist()
    qes, tes = [], []

    if verbose:
        print(f"Evaluating for epochs of {epoch_axis}...")

    fig = _convergence_figure(epoch_ticks, te_ceiling, epoch_step_to, figsize)
    redraw = _live_redraw(fig) if show_fig else None
    params = extract_attributes(SomRepresentation, skeleton)

    for step, epoch in enumerate(epoch_axis, start=1):
        if verbose:
            print(f"Training SOM for {epoch} epochs...")

        som_rep = SomRepresentation(**params)
        if fit_type == "online":
            som_rep.fit_online(X, num_iteration=epoch)
        else:
            som_rep.fit_offline(X, num_iteration=epoch)
        qes.append(som_rep.quantization_error)
        tes.append(som_rep.topographic_error)
        _extend_convergence_figure(fig, epoch_ticks[:step], qes, tes, te_ceiling, step, len(epoch_ticks))
        if redraw is not None:
            redraw()

    if show_fig and redraw is None:
        fig.show()

    return fig, qes, tes


def _convergence_figure(epoch_ticks, te_ceiling, epoch_step_to, figsize):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    width = int(figsize[0] * 100)
    height = max(320, int(figsize[1] * 100))
    xmin, xmax = float(epoch_ticks[0]), float(max(epoch_ticks[-1], epoch_step_to))
    pad = 0.5 if xmax == xmin else (xmax - xmin) * 0.04

    def _series(name, color, hover=None, x=(), y=(), mode="lines+markers", dash=None, hoverinfo=None):
        kwargs = dict(
            x=list(x), y=list(y), mode=mode, name=name,
            line=dict(color=color, dash=dash),
            marker=dict(color=color, size=8),
        )
        if hoverinfo is not None:
            kwargs["hoverinfo"] = hoverinfo
        elif hover is not None:
            kwargs["hovertemplate"] = hover
        return go.Scatter(**kwargs)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(_series("QE", "cornflowerblue", "Epoch %{x}<br>QE %{y:.4f}<extra></extra>"), secondary_y=False)
    fig.add_trace(_series("TE", "coral", "Epoch %{x}<br>TE %{y:.4f}<extra></extra>"), secondary_y=True)
    fig.add_trace(
        _series(
            f"TE acceptance ({te_ceiling:g})", "grey",
            x=(1, epoch_step_to), y=(te_ceiling, te_ceiling), mode="lines", dash="dash",
            hoverinfo="skip",
        ),
        secondary_y=True,
    )
    fig.update_layout(
        width=width, height=height, autosize=False, template="plotly_white", hovermode="x unified",
        title=dict(text=f"SOM convergence — 0/{len(epoch_ticks)} epochs"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=60, t=70, b=45),
    )
    xaxis_kwargs = dict(title_text="Epoch", range=[xmin - pad, xmax + pad])
    if len(epoch_ticks) <= 20:
        xaxis_kwargs.update(tickmode="array", tickvals=epoch_ticks)
    fig.update_xaxes(**xaxis_kwargs)
    fig.update_yaxes(
        title_text="QE", title_font=dict(color="cornflowerblue"), tickfont=dict(color="cornflowerblue"),
        rangemode="tozero", secondary_y=False,
    )
    fig.update_yaxes(
        title_text="TE", title_font=dict(color="coral"), tickfont=dict(color="coral"),
        range=_padded_zero_range([te_ceiling]), secondary_y=True,
    )
    return fig


def _padded_zero_range(values, pad_frac=0.08):
    ymax = max((float(v) for v in values), default=0.0)
    span = ymax if ymax > 0 else 1.0
    pad = span * pad_frac
    return [-pad, ymax + pad]


def _live_redraw(fig):
    try:
        from IPython import get_ipython
    except ImportError:
        return None
    shell = get_ipython()
    if shell is None:
        return None
    if shell.__class__.__name__ != "ZMQInteractiveShell" and "google.colab" not in str(type(shell)):
        return None

    import plotly.io as pio
    from IPython.display import display

    def _mimebundle():
        bundle = pio.renderers._build_mime_bundle(fig.to_dict())
        if not bundle:
            bundle = pio.renderers["plotly_mimetype"].to_mimebundle(fig.to_dict())
        return bundle

    handle = display(_mimebundle(), raw=True, display_id=True)
    if handle is None:
        return None

    def _redraw():
        handle.update(_mimebundle(), raw=True)

    return _redraw


def _extend_convergence_figure(fig, epochs_so_far, qes, tes, te_ceiling, step, n_steps):
    qe_vals = [float(v) for v in qes]
    te_vals = [float(v) for v in tes]
    fig.data[0].x, fig.data[0].y = list(epochs_so_far), qe_vals
    fig.data[1].x, fig.data[1].y = list(epochs_so_far), te_vals
    fig.update_yaxes(range=_padded_zero_range(qe_vals), secondary_y=False)
    fig.update_yaxes(range=_padded_zero_range([te_ceiling, *te_vals]), secondary_y=True)
    fig.layout.title.text = f"SOM convergence — epoch {epochs_so_far[-1]:g} ({step}/{n_steps})"
