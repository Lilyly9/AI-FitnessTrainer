export async function loadStudent() {
  const response = await fetch("./models/camera_student.json");
  if (!response.ok) throw new Error(`视觉学生模型加载失败 (${response.status})`);
  return response.json();
}

export function predictStudent(model, frames) {
  if (frames.length !== 64) return null;
  let input = Array.from({ length: 18 }, () => new Float32Array(64));
  for (let t = 0; t < 64; t++) {
    let centerX = 0, centerY = 0;
    for (let joint = 0; joint < 9; joint++) {
      centerX += frames[t][joint * 2];
      centerY += frames[t][joint * 2 + 1];
    }
    centerX /= 9; centerY /= 9;
    let sumSquares = 0;
    for (let joint = 0; joint < 9; joint++) {
      const x = frames[t][joint * 2] - centerX;
      const y = frames[t][joint * 2 + 1] - centerY;
      input[joint * 2][t] = x;
      input[joint * 2 + 1][t] = y;
      sumSquares += x * x + y * y;
    }
    const scale = Math.sqrt(sumSquares / 18) + 1e-5;
    for (let c = 0; c < 18; c++) {
      input[c][t] = (input[c][t] / scale - model.pose_mean[c]) / model.pose_std[c];
    }
  }

  const convolve = (signal, layer, padding) => {
    const time = signal[0].length;
    const output = layer.weights.map((filters, outChannel) => {
      const result = new Float32Array(time).fill(layer.bias[outChannel]);
      for (let inChannel = 0; inChannel < filters.length; inChannel++) {
        const kernel = filters[inChannel];
        for (let t = 0; t < time; t++) {
          let sum = 0;
          for (let k = 0; k < kernel.length; k++) {
            const source = t + k - padding;
            if (source >= 0 && source < time) sum += kernel[k] * signal[inChannel][source];
          }
          result[t] += sum;
        }
      }
      return result.map((x) => Math.max(0, x));
    });
    return output;
  };
  const linear = (values, layer, relu = false) => layer.weights.map((row, i) => {
    const value = row.reduce((sum, weight, j) => sum + weight * values[j], layer.bias[i]);
    return relu ? Math.max(0, value) : value;
  });

  input = convolve(input, model.conv1, 3);
  input = input.map((channel) => {
    const pooled = new Float32Array(channel.length / 2);
    for (let i = 0; i < pooled.length; i++) pooled[i] = Math.max(channel[i * 2], channel[i * 2 + 1]);
    return pooled;
  });
  input = convolve(input, model.conv2, 2);
  const pooled = input.map((channel) => channel.reduce((a, b) => a + b, 0) / channel.length);
  const hidden = linear(pooled, model.head1, true);
  const values = linear(hidden, model.head2);
  const max = Math.max(...values);
  const exp = values.map((x) => Math.exp(x - max));
  const total = exp.reduce((a, b) => a + b, 0);
  const index = exp.indexOf(Math.max(...exp));
  return { index, label: model.classes[index], confidence: exp[index] / total };
}
