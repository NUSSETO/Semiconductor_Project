// The trained network in plain JavaScript. weights.js describes its shape:
// convs: [kernel, inputs, filters, 1 when a 2x2 max pooling follows], all 'same' with ReLU
// After the last one: the average over the map, then the answer layer. It gives a score to each class,
// of which the best is the main answer, and then a yes or no to each of the eight patterns.
function waferNetwork(root) {
    'use strict';

    const { classes: CLASSES, size: SIZE, convs: CONVS, weights: WEIGHTS } = root.WAFER_MODEL;
    const HEAT = SIZE / 2 ** CONVS.filter(conv => conv[3]).length;
    const CHANNELS = CONVS[CONVS.length - 1][2];
    const OUTPUTS = root.WAFER_MODEL.outputs;
    let layers = null;

    function halfToFloat(h) {
        const exponent = (h >> 10) & 31;
        const fraction = h & 1023;
        const size = exponent ? (1 + fraction / 1024) * 2 ** (exponent - 15) : fraction * 2 ** -24;
        return h & 0x8000 ? -size : size;
    }

    function load() {
        const raw = atob(WEIGHTS);
        const values = new Float32Array(raw.length / 2);
        for (let i = 0; i < values.length; i++) {
            values[i] = halfToFloat(raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8));
        }
        let at = 0;
        const take = count => values.subarray(at, at += count);
        layers = {
            convs: CONVS.map(([k, inputs, filters, pooled]) => ({
                k, inputs, filters, pooled, weights: take(k * k * inputs * filters), bias: take(filters),
            })),
            out: take(CHANNELS * OUTPUTS), outBias: take(OUTPUTS),
        };
        if (at !== values.length) throw new Error('Unexpected number of weights');
    }

    // Which of the count old rows make up each of the SIZE new ones, as [row, share].
    function shares(count) {
        return Array.from({ length: SIZE }, (_, i) => {
            const start = i * count / SIZE, end = (i + 1) * count / SIZE;
            const parts = [];
            for (let old = Math.floor(start); old < end; old++) {
                parts.push([old, (Math.min(end, old + 1) - Math.max(start, old)) / (end - start)]);
            }
            return parts;
        });
    }

    // The same averaging as shrink() in tools/train.py: the share of passing and of failing dies.
    function toInput(wafer) {
        const input = new Float32Array(SIZE * SIZE * 2);
        const cols = shares(wafer.cols);
        shares(wafer.rows).forEach((rowParts, y) => cols.forEach((colParts, x) => {
            for (const [row, high] of rowParts) {
                for (const [col, wide] of colParts) {
                    const die = wafer.cells[row * wafer.cols + col];
                    if (die) input[(y * SIZE + x) * 2 + die - 1] += high * wide;
                }
            }
        }));
        return input;
    }

    // Zero inputs are skipped: after a ReLU most of them are zero. The others are added four at a
    // time, which reads and writes the output a quarter as often.
    function convolve(input, size, layer) {
        const { k, inputs, filters, weights, bias } = layer;
        const output = new Float32Array(size * size * filters);
        const half = k >> 1;
        const values = new Float32Array(k * k * inputs + 3), places = new Int32Array(k * k * inputs + 3);
        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                let count = 0;
                for (let ky = Math.max(0, half - y); ky < Math.min(k, size + half - y); ky++) {
                    for (let kx = Math.max(0, half - x); kx < Math.min(k, size + half - x); kx++) {
                        const from = ((y + ky - half) * size + x + kx - half) * inputs;
                        const kernel = (ky * k + kx) * inputs;
                        for (let c = 0; c < inputs; c++) {
                            const value = input[from + c];
                            if (value === 0) continue;
                            values[count] = value;
                            places[count++] = (kernel + c) * filters;
                        }
                    }
                }
                values.fill(0, count, count + 3);
                const to = (y * size + x) * filters;
                for (let f = 0; f < filters; f++) output[to + f] = bias[f];
                for (let i = 0; i < count; i += 4) {
                    const v0 = values[i], v1 = values[i + 1], v2 = values[i + 2], v3 = values[i + 3];
                    const w0 = places[i], w1 = places[i + 1], w2 = places[i + 2], w3 = places[i + 3];
                    for (let f = 0; f < filters; f++) {
                        output[to + f] += v0 * weights[w0 + f] + v1 * weights[w1 + f]
                            + v2 * weights[w2 + f] + v3 * weights[w3 + f];
                    }
                }
                for (let f = 0; f < filters; f++) if (output[to + f] < 0) output[to + f] = 0;
            }
        }
        return output;
    }

    function pool(input, size, channels) {
        const half = size >> 1;
        const output = new Float32Array(half * half * channels);
        for (let y = 0; y < half; y++) {
            for (let x = 0; x < half; x++) {
                const a = (2 * y * size + 2 * x) * channels;
                const b = a + size * channels;
                const to = (y * half + x) * channels;
                for (let c = 0; c < channels; c++) {
                    output[to + c] = Math.max(input[a + c], input[a + channels + c], input[b + c], input[b + channels + c]);
                }
            }
        }
        return output;
    }

    function dense(input, weights, bias) {
        const output = Float32Array.from(bias);
        for (let i = 0; i < input.length; i++) {
            if (input[i] === 0) continue;
            for (let j = 0; j < output.length; j++) output[j] += input[i] * weights[i * output.length + j];
        }
        return output;
    }

    function average(features) {
        const output = new Float32Array(CHANNELS);
        for (let i = 0; i < features.length; i++) output[i % CHANNELS] += features[i] / (HEAT * HEAT);
        return output;
    }

    // How much each region of the last map raised the score of the top answer
    // compared with the other classes (features times their exact gradient).
    function heatMap(features, top) {
        const pull = new Float32Array(CHANNELS);
        for (let j = 0; j < CHANNELS; j++) {
            let mean = 0;
            for (let c = 0; c < CLASSES.length; c++) mean += layers.out[j * OUTPUTS + c] / CLASSES.length;
            pull[j] = layers.out[j * OUTPUTS + top] - mean;
        }
        const heat = new Float32Array(HEAT * HEAT);
        for (let i = 0; i < features.length; i++) heat[Math.floor(i / CHANNELS)] += features[i] * pull[i % CHANNELS];
        const most = Math.max(...heat);
        return heat.map(value => most > 0 ? Math.max(0, value) / most : 0);
    }

    function predict(wafer) {
        if (!layers) load();
        let data = toInput(wafer);
        let size = SIZE;
        for (const layer of layers.convs) {
            data = convolve(data, size, layer);
            if (!layer.pooled) continue;
            data = pool(data, size, layer.filters);
            size >>= 1;
        }
        const outputs = dense(average(data), layers.out, layers.outBias);
        const scores = outputs.slice(0, CLASSES.length);
        const highest = Math.max(...scores);
        const powers = scores.map(score => Math.exp(score - highest));
        const total = powers.reduce((sum, value) => sum + value, 0);
        const top = scores.indexOf(highest);
        const present = outputs.slice(CLASSES.length).map(score => 1 / (1 + Math.exp(-score)));
        return { probs: powers.map(value => value / total), top, present, heat: heatMap(data, top) };
    }

    root.WaferModel = { CLASSES, predict };
}

(function (page) {
    'use strict';

    waferNetwork(page);

    // One answer takes about 0.05 seconds, enough to make drawing stutter,
    // so predictLater asks a copy of the network in a worker. done(prediction), or done(null) when it failed.
    const waiting = [];
    let worker = null;

    function startWorker() {
        const code = `${waferNetwork}; onmessage = event => {
            if (self.WaferModel) return postMessage(WaferModel.predict(event.data));
            self.WAFER_MODEL = event.data;
            waferNetwork(self);
        };`;
        worker = new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })));
        worker.onmessage = event => waiting.shift()(event.data);
        worker.onerror = () => waiting.shift()(null);
        worker.postMessage(page.WAFER_MODEL);
    }

    page.WaferModel.predictLater = function (wafer, done) {
        if (!worker) startWorker();
        waiting.push(done);
        worker.postMessage(wafer);
    };
})(typeof window === 'undefined' ? globalThis : window);
