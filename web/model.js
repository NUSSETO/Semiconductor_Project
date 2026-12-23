// The trained network in plain JavaScript. weights.js describes its shape:
// convs: [kernel, inputs, filters, 1 when a 2x2 max pooling follows], all 'same' with ReLU
// hidden: size of the dense layer before the answer, or 0 for an average over the map
function waferNetwork(root) {
    'use strict';

    const { classes: CLASSES, convs: CONVS, hidden: HIDDEN, weights: WEIGHTS } = root.WAFER_MODEL;
    const SIZE = 96;
    const HEAT = SIZE / 2 ** CONVS.filter(conv => conv[3]).length;
    const CHANNELS = CONVS[CONVS.length - 1][2];
    const LAST = HIDDEN || CHANNELS;    // inputs of the answer layer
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
            dense: take(HEAT * HEAT * CHANNELS * HIDDEN), denseBias: take(HIDDEN),
            out: take(LAST * CLASSES.length), outBias: take(CLASSES.length),
        };
        if (at !== values.length) throw new Error('Unexpected number of weights');
    }

    // Same rounding as cv2.INTER_NEAREST, which prepared the training data.
    function toInput(wafer) {
        const input = new Float32Array(SIZE * SIZE * 3);
        for (let y = 0; y < SIZE; y++) {
            const row = Math.floor(y * wafer.rows / SIZE) * wafer.cols;
            for (let x = 0; x < SIZE; x++) {
                input[(y * SIZE + x) * 3 + wafer.cells[row + Math.floor(x * wafer.cols / SIZE)]] = 1;
            }
        }
        return input;
    }

    // Zero inputs are skipped: after a ReLU most of them are zero.
    function convolve(input, size, layer) {
        const { k, inputs, filters, weights, bias } = layer;
        const output = new Float32Array(size * size * filters);
        const half = k >> 1;
        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                const to = (y * size + x) * filters;
                for (let f = 0; f < filters; f++) output[to + f] = bias[f];
                for (let ky = Math.max(0, half - y); ky < Math.min(k, size + half - y); ky++) {
                    for (let kx = Math.max(0, half - x); kx < Math.min(k, size + half - x); kx++) {
                        const from = ((y + ky - half) * size + x + kx - half) * inputs;
                        const kernel = (ky * k + kx) * inputs;
                        for (let c = 0; c < inputs; c++) {
                            const value = input[from + c];
                            if (value === 0) continue;
                            const w = (kernel + c) * filters;
                            for (let f = 0; f < filters; f++) output[to + f] += value * weights[w + f];
                        }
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
    function heatMap(features, last, top) {
        const pull = new Float32Array(LAST);
        for (let j = 0; j < LAST; j++) {
            if (last[j] <= 0) continue;
            let mean = 0;
            for (let c = 0; c < CLASSES.length; c++) mean += layers.out[j * CLASSES.length + c] / CLASSES.length;
            pull[j] = layers.out[j * CLASSES.length + top] - mean;
        }
        const heat = new Float32Array(HEAT * HEAT);
        for (let i = 0; i < features.length; i++) {
            if (features[i] === 0) continue;
            let gradient = HIDDEN ? 0 : pull[i % CHANNELS];
            for (let j = 0; j < HIDDEN; j++) gradient += pull[j] * layers.dense[i * HIDDEN + j];
            heat[Math.floor(i / CHANNELS)] += features[i] * gradient;
        }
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
        const last = HIDDEN ? dense(data, layers.dense, layers.denseBias).map(value => Math.max(0, value)) : average(data);
        const scores = dense(last, layers.out, layers.outBias);
        const highest = Math.max(...scores);
        const powers = scores.map(score => Math.exp(score - highest));
        const total = powers.reduce((sum, value) => sum + value, 0);
        const top = scores.indexOf(highest);
        return { probs: powers.map(value => value / total), top, heat: heatMap(data, last, top) };
    }

    root.WaferModel = { CLASSES, predict };
}

(function (page) {
    'use strict';

    waferNetwork(page);

    // One answer takes about 0.2 seconds, too long to stop the page while someone draws,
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
