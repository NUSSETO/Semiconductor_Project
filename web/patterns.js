// Made-up wafers that show one of the eight defect patterns of the WM-811K dataset.
(function (root) {
    'use strict';

    const ROWS = 45;
    const COLS = 48;
    const random = (from, to) => from + Math.random() * (to - from);

    function blank() {
        const cells = new Uint8Array(ROWS * COLS);
        eachPlace((i, x, y, radius) => { cells[i] = radius <= 1 ? 1 : 0; });
        return { rows: ROWS, cols: COLS, cells };
    }

    // x and y run from -1 to 1 across the wafer; radius 1 is its edge.
    function eachPlace(visit) {
        for (let r = 0; r < ROWS; r++) {
            for (let c = 0; c < COLS; c++) {
                const x = (c + 0.5) / COLS * 2 - 1;
                const y = (r + 0.5) / ROWS * 2 - 1;
                visit(r * COLS + c, x, y, Math.hypot(x, y));
            }
        }
    }

    // chance(x, y, radius) is the probability that a die there is defective.
    function scatter(wafer, chance) {
        eachPlace((i, x, y, radius) => {
            if (wafer.cells[i] && Math.random() < chance(x, y, radius)) wafer.cells[i] = 2;
        });
    }

    function blob(cx, cy, wide, high, dense) {
        const turn = random(0, Math.PI);
        const lumps = [random(0, 6.3), random(0, 6.3)];
        return (x, y) => {
            const dx = x - cx, dy = y - cy;
            const u = (dx * Math.cos(turn) + dy * Math.sin(turn)) / wide;
            const v = (dy * Math.cos(turn) - dx * Math.sin(turn)) / high;
            const angle = Math.atan2(v, u);
            const edge = 1 + 0.18 * Math.sin(2 * angle + lumps[0]) + 0.12 * Math.sin(5 * angle + lumps[1]);
            const distance = Math.hypot(u, v) / edge;
            return distance < 0.8 ? dense : distance < 1.1 ? dense * 0.45 : 0;
        };
    }

    const gap = (a, b) => Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));

    const MAKERS = {
        'Center': wafer => scatter(wafer, blob(random(-0.08, 0.08), random(-0.08, 0.08), random(0.25, 0.4), random(0.22, 0.36), random(0.75, 0.95))),
        'Donut': wafer => {
            const inner = random(0.2, 0.3), outer = inner + random(0.25, 0.35), dense = random(0.55, 0.8);
            const cx = random(-0.12, 0.12), cy = random(-0.12, 0.12);
            scatter(wafer, (x, y) => {
                const d = Math.hypot(x - cx, y - cy);
                return d > inner && d < outer ? dense : 0;
            });
        },
        'Edge-Loc': wafer => {
            const at = random(-Math.PI, Math.PI), span = random(0.25, 0.5), depth = random(0.14, 0.26);
            scatter(wafer, (x, y, radius) => gap(Math.atan2(y, x), at) < span && radius > 1 - depth ? 0.8 : 0);
        },
        'Edge-Ring': wafer => {
            const depth = random(0.07, 0.13), dense = random(0.75, 0.95);
            const open = random(-Math.PI, Math.PI), missing = random(0, 0.5);
            scatter(wafer, (x, y, radius) => radius > 1 - depth && gap(Math.atan2(y, x), open) > missing ? dense : 0);
        },
        'Loc': wafer => {
            const at = random(-Math.PI, Math.PI), away = random(0.45, 0.6);
            scatter(wafer, blob(away * Math.cos(at), away * Math.sin(at), random(0.16, 0.26), random(0.12, 0.2), random(0.8, 0.95)));
        },
        'Near-full': wafer => { const dense = random(0.86, 0.97); scatter(wafer, () => dense); },
        'Random': wafer => { const dense = random(0.25, 0.4); scatter(wafer, () => dense); },
        'Scratch': wafer => {
            let x = random(-0.45, 0.45), y = random(-0.45, 0.45), heading = random(-Math.PI, Math.PI);
            const bend = random(-0.035, 0.035);
            const steps = Math.round(random(28, 50));
            for (let i = 0; i < steps && Math.hypot(x, y) < 0.95; i++) {
                const c = Math.floor((x + 1) / 2 * COLS), r = Math.floor((y + 1) / 2 * ROWS);
                if (wafer.cells[r * COLS + c] && Math.random() < 0.95) wafer.cells[r * COLS + c] = 2;
                x += Math.cos(heading) * 1.8 / COLS;
                y += Math.sin(heading) * 1.8 / ROWS;
                heading += bend;
            }
        },
    };

    // faint runs from 0 (clear) to 1: more of the pattern is missing and more
    // unrelated dies fail. Near-full and Random are only a density, so they stay.
    function make(name, faint = 0) {
        const wafer = blank();
        MAKERS[name](wafer);
        if (name === 'Near-full' || name === 'Random') return wafer;
        const lost = 0.4 * faint;
        const noise = random(0.01, 0.05) + 0.06 * faint;
        eachPlace(i => { if (wafer.cells[i] === 2 && Math.random() < lost) wafer.cells[i] = 1; });
        scatter(wafer, () => noise);
        return wafer;
    }

    // Several patterns on one wafer: a die fails when it fails in any of them.
    function mix(names) {
        const wafer = make(names[0]);
        for (const name of names.slice(1)) {
            make(name).cells.forEach((die, i) => { if (die === 2) wafer.cells[i] = 2; });
        }
        return wafer;
    }

    root.WaferPatterns = { blank, make, mix };
})(typeof window === 'undefined' ? globalThis : window);
