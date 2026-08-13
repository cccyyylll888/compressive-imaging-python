"""Print TikZ code for the two-layer neural network used in the book."""

blue = "cyan!25"
red = "red!50"

box_height = 0.7
width_hidden = 3.0
box_sep = 0.3
layer_sep = 1.4
nbr_input_nodes = 5
nbr_hidden_layers = 3
nbr_last_layers = 2


def _layer_height(count: int) -> float:
    """Return the total height occupied by ``count`` nodes."""
    return box_height * count + box_sep * (count - 1)


def _center_y(node_nbr: int, count: int, baseline: float = 0.0) -> float:
    """Return the vertical center of a node numbered from top to bottom."""
    nodes_below = count - node_nbr
    return baseline + 0.5 * box_height + nodes_below * (box_height + box_sep)


def center_input_node(node_nbr: int) -> tuple[float, float]:
    """Return the center of an input node (``node_nbr = 1, ..., 5``)."""
    return 0.5 * box_height, _center_y(node_nbr, nbr_input_nodes)


def center_hidden_layer(node_nbr: int) -> tuple[float, float]:
    """Return the center of a node in the hidden layer."""
    baseline = (_layer_height(nbr_input_nodes) - _layer_height(nbr_hidden_layers)) / 2
    cx = layer_sep + 0.5 * width_hidden + box_height
    return cx, _center_y(node_nbr, nbr_hidden_layers, baseline)


def center_last_layer(node_nbr: int) -> tuple[float, float]:
    """Return the center of a node in the output layer."""
    baseline = (_layer_height(nbr_input_nodes) - _layer_height(nbr_last_layers)) / 2
    cx = 2 * layer_sep + 1.5 * width_hidden + box_height
    return cx, _center_y(node_nbr, nbr_last_layers, baseline)


def draw_input_node(node_nbr: int) -> None:
    """Print one square input node."""
    cx, cy = center_input_node(node_nbr)
    radius = 0.5 * box_height
    print(
        rf"\fill[{blue}] ({cx - radius:g},{cy - radius:g}) "
        rf"rectangle ({cx + radius:g},{cy + radius:g});"
    )
    print(rf"\node at ({cx:g},{cy:g}) {{$x_{{{node_nbr}}}$}};")


def _draw_wide_node(node_nbr: int, layer: int, center: tuple[float, float]) -> None:
    """Print a wide neuron block for a hidden or output layer."""
    cx, cy = center
    half_width = 0.5 * width_hidden
    half_height = 0.5 * box_height
    print(
        rf"\fill[{red}] ({cx - half_width:g},{cy - half_height:g}) "
        rf"rectangle ({cx + half_width:g},{cy + half_height:g});"
    )
    print(
        rf"\node at ({cx:g},{cy:g}) "
        rf"{{$\sigma((W^{{({layer})}} \cdot + b^{{({layer})}})_{{{node_nbr}}})$}};"
    )


def draw_hidden_layer(node_nbr: int) -> None:
    """Print one hidden-layer node."""
    _draw_wide_node(node_nbr, 1, center_hidden_layer(node_nbr))


def draw_last_layer(node_nbr: int) -> None:
    """Print one output-layer node."""
    _draw_wide_node(node_nbr, 2, center_last_layer(node_nbr))


def _draw_arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
    """Print one light-gray directed connection."""
    print(rf"\draw[-latex, black!25] ({start[0]:g},{start[1]:g}) -- ({end[0]:g},{end[1]:g});")


def draw_arrows_lay1(node_nbr: int) -> None:
    """Connect one input node to all hidden nodes."""
    cx, cy = center_input_node(node_nbr)
    start = (cx + 0.3 * box_height, cy)
    offset = box_height * (nbr_input_nodes - node_nbr) / (nbr_input_nodes - 1)
    baseline = (_layer_height(nbr_input_nodes) - _layer_height(nbr_hidden_layers)) / 2
    end_x = box_height + layer_sep
    for hidden_nbr in range(nbr_hidden_layers):
        end_y = baseline + hidden_nbr * (box_height + box_sep) + offset
        _draw_arrow(start, (end_x, end_y))


def draw_arrows_lay2(node_nbr: int) -> None:
    """Connect one hidden node to all output nodes."""
    cx, cy = center_hidden_layer(node_nbr)
    start = (cx + 0.3 * width_hidden, cy)
    offset = box_height * (nbr_hidden_layers - node_nbr) / (nbr_hidden_layers - 1)
    baseline = (_layer_height(nbr_input_nodes) - _layer_height(nbr_last_layers)) / 2
    end_x = box_height + 2 * layer_sep + width_hidden
    for output_nbr in range(nbr_last_layers):
        end_y = baseline + output_nbr * (box_height + box_sep) + offset
        _draw_arrow(start, (end_x, end_y))


def draw_arrows_lay3(node_nbr: int) -> None:
    """Connect one output-layer node to the final output label."""
    cx, cy = center_last_layer(node_nbr)
    end_x = box_height + 3 * layer_sep + 2 * width_hidden
    output_height = _layer_height(nbr_input_nodes)
    end_y = output_height / 2 + (nbr_last_layers - node_nbr - 0.5) * 0.1 * cy
    _draw_arrow((cx + 0.5 * width_hidden, cy), (end_x, end_y))


def _draw_layer_title(xpos: float, ypos: float, text: str) -> None:
    """Print a centered title above one layer."""
    print(rf"\node[align=center, above] at ({xpos:g},{ypos:g}) {{{text}}};")


def main() -> None:
    """Print the complete network diagram to standard output."""
    for node_nbr in range(1, nbr_input_nodes + 1):
        draw_arrows_lay1(node_nbr)
        draw_input_node(node_nbr)
    _draw_layer_title(
        0.5 * box_height,
        nbr_input_nodes * (box_height + box_sep) - box_sep,
        r"Input\\layer",
    )

    for node_nbr in range(1, nbr_hidden_layers + 1):
        draw_arrows_lay2(node_nbr)
        draw_hidden_layer(node_nbr)
    _draw_layer_title(
        box_height + layer_sep + 0.5 * width_hidden,
        (_layer_height(nbr_input_nodes) + _layer_height(nbr_hidden_layers)) / 2,
        r"Hidden\\layer",
    )

    for node_nbr in range(1, nbr_last_layers + 1):
        draw_arrows_lay3(node_nbr)
        draw_last_layer(node_nbr)
    _draw_layer_title(
        box_height + 2 * layer_sep + 1.5 * width_hidden,
        (_layer_height(nbr_input_nodes) + _layer_height(nbr_last_layers)) / 2,
        r"Output\\layer",
    )

    output_height = _layer_height(nbr_input_nodes)
    output_x = box_height + 3 * layer_sep + 2 * width_hidden
    print(rf"\node[align=center, right] at ({output_x:g},{output_height / 2:g}) {{Output}};")


if __name__ == "__main__":
    main()
