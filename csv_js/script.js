"using strict";


class Dataseries
{
    constructor(id, name, strokeStyle)
    {
        this.id = id
        this.name = name;
        this.values = [];
        this.strokeStyle = strokeStyle;
        this.scale = 1.0;
        this.offset = 0;
    }

    scaledValueAt(row)
    {
        return this.values[row] * this.scale + this.offset;
    }

    applyStyle(ctx)
    {
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        ctx.lineWidth = 3.5;
        ctx.strokeStyle = this.strokeStyle;
    }
}

class Range
{
    constructor(start, stop)
    {
        this.start = Math.min(start, stop);
        this.stop = Math.max(start, stop);
    }

    length()
    {
        return this.stop - this.start;
    }
}

class Chart
{
    constructor(csv)
    {
        this.stylesForDataseries = ["rgb(200 0 0)", "rgb(0 200 0)", "rgb(0, 0, 200)",
            "rgb(200 200 0)", "rgb(200 0 200)", "rgb(0 200 200)"];

        this.mouse_x = -1;
        this.mouse_y = -1
        this.dragging_selection = false;
        this.dragging_visible = false;
        this.drag_start_x = 0;
        this.drag_start_y = 0;
        this.selection = new Range(0, 0);

        this.labels = [];
        this.labelsRaw = [];
        this.valueMax = 0;
        this.numRows = 0;
        const rows = csv.split("\n");
        const header = rows[0].split(";");
        const firstCell = header[0];
        var firstRow = 1; // Skip header row
        var firstColumn = 0;
        if (firstCell == "") {
            firstColumn = 1;
            console.log("First cell is empty => first row is header and first column are labels");
        }
        else {
            if (!isNaN(firstCell)) {
                firstRow = 0;
                console.log("First cell is a number => no header or labels, just data");
            }
            else {
                console.log("First cell is a text => first row is header, but no labels");
            }
        }
        this.dataseries = []
        for (var dataseriesIndex = firstColumn; dataseriesIndex < header.length; ++dataseriesIndex) {
            var name = undefined;
            if (firstRow == 1) {
                name = header[dataseriesIndex];
            }
            this.dataseries.push(new Dataseries(this.dataseries.length, name, this.stylesForDataseries[dataseriesIndex-1]))
        }
        for (var rowIndex = firstRow; rowIndex < rows.length; ++rowIndex) {
            const row = rows[rowIndex];
            if (row != "") {
                const fields = row.split(";");
                for (var dataseriesIndex = firstColumn; dataseriesIndex < fields.length; ++dataseriesIndex) {
                    const value = Number(fields[dataseriesIndex]);
                    if (value > this.valueMax) {
                        this.valueMax = value;
                    }
                    this.dataseries[dataseriesIndex-firstColumn].values.push(value);
                }
                var label = fields[0];
                if (!isNaN(label)) {
                    var date = new Date(Number(label) * 1000);
                    var hours = date.getHours();
                    var minutes = "0" + date.getMinutes();
                    var seconds = "0" + date.getSeconds();
                    var formattedTime = hours + ':' + minutes.substr(-2) + ':' + seconds.substr(-2);
                    label = formattedTime;
                }
                this.labelsRaw.push(fields[0]);
                this.labels.push(label);
                this.numRows++;
            }
        }
        this.visibleRange = new Range(0, this.numRows);
        this.updateLegend();
        this.updateSizes();
    }

    updateLegend()
    {
        const legend = document.getElementById("chart-legend");
        legend.innerHTML = "";
        for (const dataseries of this.dataseries) {
            const legendEntry = document.createElement("div");
            legendEntry.classList.add('chart-legend-entry');
            const seriesName = document.createElement("div");
            seriesName.innerText = dataseries.name;
            seriesName.classList.add('chart-legend-entry-name');
            const colorSample = document.createElement("canvas");
            colorSample.classList.add('chart-legend-entry-sample');
            colorSample.width = 20;
            colorSample.height = 20;
            const ctx = colorSample.getContext("2d");
            ctx.beginPath();
            ctx.moveTo(5, colorSample.height / 2);
            ctx.lineTo(colorSample.width - 5, colorSample.height / 2);
            dataseries.applyStyle(ctx);
            ctx.stroke();
            legendEntry.appendChild(colorSample);
            legendEntry.appendChild(seriesName);
            legend.appendChild(legendEntry);
        }

        const details = document.getElementById("chart-details");
        details.innerHTML = "";
        const table = document.createElement("table");

        const tableRow = document.createElement("tr");
        const tableCell1 = document.createElement("td");
        const tableCell2 = document.createElement("td");
        tableCell1.innerText = "Label";
        tableCell2.innerText = "321";
        tableCell2.id = "chart-details-label";
        tableRow.appendChild(tableCell1);
        tableRow.appendChild(tableCell2);
        table.appendChild(tableRow);

        for (var dataseriesIndex = 0; dataseriesIndex < this.dataseries.length; ++dataseriesIndex) {
            const dataseries = this.dataseries[dataseriesIndex];
            const tableRow = document.createElement("tr");
            const tableCell1 = document.createElement("td");
            const tableCell2 = document.createElement("td");
            tableCell1.innerText = dataseries.name;
            tableCell2.innerText = "321";
            tableCell2.id = "chart-details-series-" + dataseriesIndex + "-value";
            tableRow.appendChild(tableCell1);
            tableRow.appendChild(tableCell2);
            table.appendChild(tableRow);
        }

        details.appendChild(table);

        /*
        const ranges_table = document.createElement("table");
        var ranges_table_row = document.createElement("tr");
        ranges_table.appendChild(ranges_table_row);
        details.appendChild(ranges_table);
        */

        // populate dataseries-config
        const dataseriesConfigTabs = document.getElementById("dataseries-config-tabs");
        for (const dataseries of this.dataseries) {
            var tab = document.createElement("div");
            tab.id = "dataseries-config-tab-" + dataseries.id;
            tab.classList.add("dataseries-config-tab");
            tab.innerText = dataseries.name;
            tab.addEventListener("click", (e) => { this.dataseriesConfigTabClicked(dataseries.id); });
            dataseriesConfigTabs.appendChild(tab);
        }
        this.dataseriesConfigTabClicked(this.dataseries[0].id);
    }

    updateSizes()
    {
        this.canvas = document.getElementById("chart-canvas");
        this.chartHeight = this.canvas.clientHeight;
        this.chartWidth = this.canvas.clientWidth;
        this.canvas.width = this.chartWidth;
        this.canvas.height = this.chartHeight;
        this.ctx = this.canvas.getContext("2d");
        this.bar_w = this.chartWidth / (this.visibleRange.length()-1);
        this.y_scale = (this.chartHeight-10) / this.valueMax;
    }

    getDuration(a, b)
    {
        var seconds = b - a;
        var minutes = Math.floor(seconds / 60);
        var result = "";
        if (minutes > 0) {
            var hours = Math.floor(minutes / 60);
            if (hours > 0) {
                result += " " + hours + "h ";
                minutes -= hours * 60;
                seconds -= hours * 60 * 60;
            }
            result += " " + minutes + "m ";
            seconds -= minutes * 60;
        }
        seconds = Math.round(seconds * 1000) / 1000;
        result += " " + seconds + "s"
        return result;
    }

    pixelToRow(x)
    {
        return Math.round(x / this.bar_w) + this.visibleRange.start;
    }

    rowToPixel(x)
    {
        return (x - this.visibleRange.start) * this.bar_w;
    }

    pixelToValue(y)
    {
        return (this.chartHeight - y) / this.y_scale;
    }

    valueToPixel(v)
    {
        return this.chartHeight - (v * this.y_scale);
    }

    draw()
    {
        const chartHeight = this.chartHeight;
        const chartWidth = this.chartWidth;
        const ctx = this.ctx;

        // background
        ctx.clearRect(0, 0, chartWidth, chartHeight);
        // selection background
        if (this.selection.length() != 0) {
            ctx.fillStyle = "#ffff66";
            const a = this.rowToPixel(this.selection.start);
            const b = this.rowToPixel(this.selection.stop);
            ctx.fillRect(a, 0, b - a, chartHeight);
        }

        // plots
        for (var dataseriesIndex = 0; dataseriesIndex < this.dataseries.length; ++dataseriesIndex) {
            const dataseries = this.dataseries[dataseriesIndex];
            // method 1 - draw line through all samples, even at subpixel pitch
            /*
            var x = 0;
            ctx.beginPath();
            for (var rowIndex = this.visibleRange.start; rowIndex < this.visibleRange.stop; ++rowIndex) {
                const value = dataseries.scaledValueAt(rowIndex);
                const y = this.valueToPixel(value);
                ctx.lineTo(x, y);
                x += this.bar_w;
            }
            dataseries.applyStyle(ctx);
            ctx.stroke();
            */

            // method 2 - bar graph
            ctx.beginPath();
            for (var x = 0; x < chartWidth; ++x) {
                const rowIndex = this.pixelToRow(x);
                const value = dataseries.scaledValueAt(rowIndex);
                const y = this.valueToPixel(value);
                ctx.moveTo(x, chartHeight);
                ctx.lineTo(x, y);
            }
            dataseries.applyStyle(ctx);
            ctx.lineWidth = 1;
            ctx.stroke();
        }

        // cursor position
        if (this.mouse_x != -1) {
            ctx.beginPath();
            ctx.moveTo(this.mouse_x, 0);
            ctx.lineTo(this.mouse_x, chartHeight);
            ctx.moveTo(0, this.mouse_y);
            ctx.lineTo(chartWidth, this.mouse_y);
            ctx.lineWidth = 1;
            ctx.strokeStyle = "gray"
            ctx.stroke();
            const rowIndex = this.pixelToRow(this.mouse_x);
            for (var dataseriesIndex = 0; dataseriesIndex < this.dataseries.length; ++dataseriesIndex) {
                const dataseries = this.dataseries[dataseriesIndex];
                const value = dataseries.scaledValueAt(rowIndex);
                ctx.beginPath();
                const y = this.valueToPixel(value);
                ctx.moveTo(0, y);
                ctx.lineTo(this.chartWidth, y);
                ctx.lineWidth = 1;
                ctx.strokeStyle = dataseries.strokeStyle;
                ctx.stroke();
                const detailsValue = document.getElementById("chart-details-series-" + dataseriesIndex + "-value");
                detailsValue.innerText = dataseries.values[rowIndex];
            }
            const detailsLabel = document.getElementById("chart-details-label");
            detailsLabel.innerText = this.labels[rowIndex];

            document.getElementById("chart-ranges-details-file-start").innerText = this.labels[0];
            document.getElementById("chart-ranges-details-file-stop").innerText = this.labels[this.numRows-1];
            document.getElementById("chart-ranges-details-file-duration").innerText = this.getDuration(this.labelsRaw[0], this.labelsRaw[this.numRows-1]);

            document.getElementById("chart-ranges-details-window-start").innerText = this.labels[this.visibleRange.start];
            document.getElementById("chart-ranges-details-window-stop").innerText = this.labels[this.visibleRange.stop-1];
            document.getElementById("chart-ranges-details-window-duration").innerText = this.getDuration(this.labelsRaw[this.visibleRange.start], this.labelsRaw[this.visibleRange.stop-1]);

            document.getElementById("chart-ranges-details-selection-start").innerText = this.labels[this.selection.start];
            document.getElementById("chart-ranges-details-selection-stop").innerText = this.labels[this.selection.stop];
            document.getElementById("chart-ranges-details-selection-duration").innerText = this.getDuration(this.labelsRaw[this.selection.start], this.labelsRaw[this.selection.stop]);
        }

    }

    dataseriesConfigTabClicked(dataseriesIndex)
    {
        console.log("Switching to dateseries", dataseriesIndex, "config tab");
        for (const dataseries of this.dataseries) {
            var tab = document.getElementById("dataseries-config-tab-" + dataseries.id);
            if (dataseries.id == dataseriesIndex) {
                tab.classList.add("active");
                tab.classList.remove("inactive");
                document.getElementById("dataseries-config-scale").value = dataseries.scale;
                document.getElementById("dataseries-config-scale").dataseriesId = dataseries.id;
                document.getElementById("dataseries-config-offset").value = dataseries.offset;
                document.getElementById("dataseries-config-offset").dataseriesId = dataseries.id;
            }
            else {
                tab.classList.remove("active");
                tab.classList.add("inactive");
            }
        }
    }

    mouseMove(x, y)
    {
        this.mouse_x = x;
        this.mouse_y = y;
        if (this.dragging_selection) {
            const current = this.pixelToRow(this.mouse_x);
            const origin = this.pixelToRow(this.drag_start_x);
            this.selection = new Range(current, origin);
        }
        if (this.dragging_visible) {
            this.dragging_visible_happened = true;
            const delta_pixels = this.drag_start_x - this.mouse_x;
            const delta_rows = Math.round(delta_pixels / this.bar_w);
            if (Math.abs(delta_rows) > 0) {
                const range = this.visibleRange.length();
                this.visibleRange.start += delta_rows;
                this.visibleRange.stop = this.visibleRange.start + range;
                if (this.visibleRange.stop >= this.numRows) {
                    this.visibleRange.stop = this.numRows;
                    this.visibleRange.start = this.visibleRange.stop - range;
                }
                if (this.visibleRange.start < 0) {
                    this.visibleRange.start = 0;
                    this.visibleRange.stop = range;
                }
                this.drag_start_x = this.mouse_x;
                this.updateSizes();
                this.draw();
            }
        }
        this.draw();
    }

    mouseUp(button)
    {
        if (this.dragging_selection == true && button == 0) {
            this.dragging_selection = false;
        }
        if (this.dragging_visible == true && button == 2) {
            this.dragging_visible = false;
            if (this.dragging_visible_happened == false) {
                this.mouseClick(2);
            }
        }
    }

    mouseDown(button)
    {
        if (button == 0) { // left
            this.dragging_selection = true;
            this.drag_start_x = this.mouse_x;
            this.drag_start_y = this.mouse_y;
        }
        if (button == 2) { // right
            this.dragging_visible = true;
            this.dragging_visible_happened = false;
            this.drag_start_x = this.mouse_x;
            this.drag_start_y = this.mouse_y;
        }
    }

    mouseDouble(button) {
        console.log("mouse double click", button);
        if (button == 0) { // left
            this.visibleRange.start = this.selection.start;
            this.visibleRange.stop = this.selection.stop;
            this.updateSizes();
            this.draw();
        }
    }

    mouseClick(button) {
        console.log("mouse click", button);
        if (button == 2) { // right
            this.selection.start = 0;
            this.selection.stop = 0;
            this.draw();
        }
    }

    zoom(scale)
    {
        const currentRange = this.visibleRange.length();
        const newRange = Math.min(Math.round(currentRange * scale), this.numRows);
        const pivot = this.pixelToRow(this.mouse_x);
        const pivotPosition = (pivot - this.visibleRange.start) / currentRange;
        this.visibleRange.start = Math.round(pivot - newRange * pivotPosition);
        this.visibleRange.stop = this.visibleRange.start + newRange;
        if (this.visibleRange.start < 0) {
            this.visibleRange.start = 0;
            this.visibleRange.stop = newRange;
        }
        if (this.visibleRange.stop >= this.numRows) {
            this.visibleRange.stop = this.numRows;
            this.visibleRange.start = this.visibleRange.stop - newRange;
        }
        this.updateSizes();
        this.draw();
    }

    zoomIn()
    {
        this.zoom(0.75);
    }

    zoomOut()
    {
        this.zoom(1.25);
    }
}



global_chart = undefined;

function readSingleFile(e)
{
    var reader = new FileReader();
    reader.onload = (e) => { parseFile(e.target.result); };
    reader.readAsText(e.target.files[0]);
    document.getElementById('file-input').style.display = "none";
}

function parseFile(contents)
{
    console.log("parsing file");
    global_chart = new Chart(contents);
    global_chart.draw();
    document.getElementById('chart-container').style.display = "flex";
    canvasResize();
}

function canvasMouseMove(e)
{
    if (global_chart != undefined) {
        var rect = document.getElementById("chart-canvas").getBoundingClientRect();
        global_chart.mouseMove(e.clientX - rect.left, e.clientY - rect.top);
    }
}

function canvasMouseUp(e)
{
    global_chart.mouseUp(e.button);
}

function canvasMouseDown(e)
{
    global_chart.mouseDown(e.button);
}

function canvasMouseDouble(e)
{
    global_chart.mouseDouble(e.button);
}

function canvasMouseClick(e)
{
//    global_chart.mouseClick(e.button);
}

function canvasContextMenu(e)
{
//    global_chart.mouseClick(2);
    e.preventDefault();
}

function canvasMouseWheel(e)
{
    if (e.deltaY < 0) {
        global_chart.zoomIn();
    }
    else {
        global_chart.zoomOut();
    }
}

function canvasResize(e)
{
    global_chart.updateSizes()
    global_chart.draw();
}

function dataseriesConfigOffsetChange(e)
{
    console.log(e);
    console.log(e.target.value);
    global_chart.dataseries[e.target.dataseriesId].offset = e.target.value;
    global_chart.draw();
}

function dataseriesConfigScaleChange(e)
{
    console.log(e);
    global_chart.dataseries[e.target.dataseriesId].scale = e.target.value;
    global_chart.draw();
}

function onLoad()
{
    console.log("Hello, World!");
    if (window.hasOwnProperty("embeddedFile")) {
        console.log("Using embedded file");
        parseFile(embeddedFile);
        document.getElementById('file-input').style.display = "none";
    }
    else {
        console.log("Waiting for user to load a file");
        document.getElementById('file-input').style.display = "block";
        document.getElementById('file-input')
          .addEventListener('change', readSingleFile, false);
    }
    document.getElementById('chart-canvas').addEventListener('mousemove', canvasMouseMove);
    document.getElementById('chart-canvas').addEventListener('mouseup', canvasMouseUp);
    document.getElementById('chart-canvas').addEventListener('mousedown', canvasMouseDown);
    document.getElementById('chart-canvas').addEventListener('dblclick', canvasMouseDouble);
    document.getElementById('chart-canvas').addEventListener('click', canvasMouseClick);
    document.getElementById('chart-canvas').addEventListener('contextmenu', canvasContextMenu);
    document.getElementById('chart-canvas').addEventListener('wheel', canvasMouseWheel);
    window.addEventListener('resize', canvasResize);
    document.getElementById("dataseries-config-scale").addEventListener("input", dataseriesConfigScaleChange);
    document.getElementById("dataseries-config-offset").addEventListener("input", dataseriesConfigOffsetChange);
}
