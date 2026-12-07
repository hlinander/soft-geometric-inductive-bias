function setupCliffordDemo() {
  const demo = document.getElementById("weight-demo");
  const controls = demo.querySelector(".weight-controls");
  const angle = demo.querySelector("#weight-angle");
  const angleValue = demo.querySelector("#angle-value");
  const inputResult = demo.querySelector("#input-rotation-result");
  const outputResult = demo.querySelector("#output-rotation-result");
  const verdict = demo.querySelector(".rotation-verdict");
  const plot = demo.querySelector(".coefficient-groups");
  const basis = ["1", "e₁", "e₂", "e₁₂"];
  const input = [0, 1, 0, 0];
  const tolerance = 1e-10;

  const bars = basis.map(blade => {
    const pair = document.createElement("div");
    pair.className = "coefficient-pair";
    const label = document.createElement("span");
    label.className = "basis-label";
    label.textContent = blade;
    pair.append(label);
    plot.append(pair);
    function appendBar() {
      const lane = document.createElement("span");
      const bar = document.createElement("span");
      lane.className = "coefficient-lane";
      bar.className = "coefficient-bar";
      lane.append(bar);
      pair.append(lane);
      return bar;
    }
    return [appendBar(), appendBar()];
  });

  // A planar rotation acts on vector components and fixes both 1 and e₁₂.
  function rotate([s, x, y, b], cos, sin) {
    return [s, cos * x - sin * y, sin * x + cos * y, b];
  }

  function layer([s, x, y, b], weight) {
    // Left multiplication by e₁ sends (1, e₁, e₂, e₁₂) to (e₁, 1, e₁₂, e₂).
    return weight === "scalar" ? [s, x, y, b] : [x, s, b, y];
  }

  function expression(components) {
    let result = "";
    let rounded = false;
    components.forEach((value, i) => {
      const magnitude = Math.abs(value);
      if (magnitude < tolerance) return;
      const decimal = Number(magnitude.toFixed(2));
      rounded ||= Math.abs(magnitude - decimal) > tolerance;
      const coefficient = Math.abs(magnitude - 0.5) < tolerance ? "½" : String(decimal);
      const sign = value < 0 ? "−" : "+";
      result += result ? " " + sign + " " : (value < 0 ? "−" : "");
      if (i === 0 || decimal !== 1) result += coefficient;
      if (i !== 0) result += basis[i];
    });
    return (rounded ? "≈ " : "= ") + (result || "0");
  }

  function render() {
    const weight = demo.querySelector('input[name="clifford-weight"]:checked').value;
    const degrees = Number(angle.value);
    const radians = degrees * Math.PI / 180;
    const cos = Math.cos(radians);
    const sin = Math.sin(radians);
    const inputThenLayer = layer(rotate(input, cos, sin), weight);
    const layerThenRotation = rotate(layer(input, weight), cos, sin);
    const agree = inputThenLayer.every((v, i) => Math.abs(v - layerThenRotation[i]) < tolerance);

    angleValue.textContent = degrees + "°";
    angle.setAttribute("aria-valuetext", degrees + " degrees");
    demo.style.setProperty("--dial-angle", -degrees + "deg");
    inputResult.textContent = expression(inputThenLayer);
    outputResult.textContent = expression(layerThenRotation);
    [inputThenLayer, layerThenRotation].forEach((components, path) => {
      components.forEach((value, i) => {
        const bar = bars[i][path];
        bar.style.height = (Math.abs(value) < tolerance ? 0 : Math.abs(value) * 50) + "%";
        bar.classList.toggle("negative", value < -tolerance);
      });
    });
    const heading = agree ? "Outputs agree." : "Outputs differ.";
    let explanation = "With w = 1, both orders give the rotated input at every angle.";
    if (weight === "vector") {
      explanation = agree
        ? "At this angle the rotation is the identity. Change the angle to see how the fixed vector weight breaks rotation equivariance."
        : "The fixed vector weight breaks rotation equivariance. Applying the layer first gives e₁ ⋆ e₁ = 1, a scalar that rotations leave unchanged.";
    }
    if (verdict.firstElementChild.textContent !== heading) verdict.firstElementChild.textContent = heading;
    if (verdict.lastElementChild.textContent !== explanation) verdict.lastElementChild.textContent = explanation;
  }

  controls.addEventListener("input", render);
  window.addEventListener("pageshow", render);
  render();
  demo.querySelector("#weight-example").hidden = true;
  controls.hidden = false;
}

setupCliffordDemo();
