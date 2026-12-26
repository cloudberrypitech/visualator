import matplotlib.pyplot as plt
import numpy as np


def _validate_1d(values, name="values"):
    arr = np.atleast_1d(values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"'{name}' must be a non-empty 1D list or array.")
    return arr


def _validate_xy(xdata, ydata):
    x = _validate_1d(xdata, "xdata")
    y = _validate_1d(ydata, "ydata")
    if len(x) != len(y):
        raise ValueError(f"xdata ({len(x)}) and ydata ({len(y)}) must have the same length.")
    return x, y


def bar_graph(values, categories=None, labelx="Category", labely="Value", title="Bar Graph"):
    data = _validate_1d(values)
    x_pos = range(len(data))

    plt.figure()
    plt.bar(x_pos, data)
    if categories is not None:
        if len(categories) != len(data):
            raise ValueError("Length of 'categories' must match 'values'.")
        plt.xticks(x_pos, categories)
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.show()


def horizontal_bar_graph(values, categories=None, labelx="Value", labely="Category", title="Horizontal Bar Graph"):
    data = _validate_1d(values)
    y_pos = range(len(data))

    plt.figure()
    plt.barh(y_pos, data)
    if categories is not None:
        if len(categories) != len(data):
            raise ValueError("Length of 'categories' must match 'values'.")
        plt.yticks(y_pos, categories)
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.show()


def line_graph(xdata, ydata, labelx="X", labely="Y", title="Line Graph", marker="o"):
    x, y = _validate_xy(xdata, ydata)

    plt.figure()
    plt.plot(x, y, marker=marker)
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()


def scatter_graph(xdata, ydata, labelx="X", labely="Y", title="Scatter Plot"):
    x, y = _validate_xy(xdata, ydata)

    plt.figure()
    plt.scatter(x, y, alpha=0.7)
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.show()


def histogram(values, bins="auto", labelx="Value", labely="Frequency", title="Histogram"):
    data = _validate_1d(values)

    plt.figure()
    plt.hist(data, bins=bins, edgecolor="black", alpha=0.8)
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.show()


def pie_chart(values, labels=None, title="Pie Chart"):
    data = _validate_1d(values)
    if np.any(data < 0):
        raise ValueError("Pie chart values cannot be negative.")
    if labels is not None and len(labels) != len(data):
        raise ValueError("Length of 'labels' must match 'values'.")

    plt.figure()
    plt.pie(data, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.title(title)
    plt.axis("equal")
    plt.show()


def box_plot(datasets, labels=None, labelx="Group", labely="Value", title="Box Plot"):
    plt.figure()
    plt.boxplot(datasets, tick_labels=labels)
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.show()


def heat_map(values, labelx="X", labely="Y", title="Heat Map", cmap="viridis"):
    try:
        data = np.array(values, dtype=float)
    except ValueError:
        raise ValueError("All rows in 'values' must have the same length and contain only numbers.")

    if data.ndim == 1:
        data = data.reshape(1, -1)
    elif data.ndim != 2:
        raise ValueError(f"Expected a 2D grid, but got {data.ndim}D data.")

    plt.figure()
    plt.imshow(data, cmap=cmap, aspect="auto")
    plt.colorbar()
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.show()
