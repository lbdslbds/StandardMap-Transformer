// Optional local tests. The reports themselves need no JavaScript packages.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");

function report(filename, context) {
  const file = path.join(__dirname, "..", "docs", "results", filename);
  const dom = new JSDOM(fs.readFileSync(file, "utf8"), { runScripts: "outside-only" });
  const w = dom.window;
  const d = w.document;
  const $ = id => d.getElementById(id);
  context.after(() => w.close());
  w.ResizeObserver = class { observe() {} };
  w.matchMedia = () => ({ matches: false });
  return { w, d, $ };
}

test("offline curves, condition selection, horizon and sorting", t => {
  const { w, d, $ } = report("report.html", t);
  const data = JSON.parse($("payload").textContent);
  assert.equal(data.length, 19);
  assert.deepEqual(Array.from(d.querySelectorAll("nav a"), a => a.getAttribute("href")),
    ["study.html", "study.html#deployment", "study.html#long", "study.html#observed"]);
  const svg = $("lineplot");
  const width = value => Object.defineProperty(svg, "clientWidth", { value, configurable: true });
  width(780);
  Object.defineProperty(svg, "clientHeight", { value: 270 });
  w.eval(d.scripts[1].textContent);
  assert.equal($("choice").options.length, data.length);
  for (const [index, sample] of data.entries()) {
    width(780);
    $("choice").value = String(index);
    $("choice").onchange();
    assert.equal($("rows").rows.length, sample.models.length);
    const trained = sample.models.find(r => r.parameters);
    if (trained) {
      assert.ok($("context").textContent.includes(trained.updates.toLocaleString("zh-CN") + " 次更新"));
      assert.ok($("context").textContent.includes(trained.windows.toLocaleString("zh-CN") + " 个窗口"));
      assert.ok(trained.gmacs > 0);
    }
    assert.ok(svg.querySelectorAll("polyline").length);
    const enabled = () => d.querySelectorAll("input:checked").length;
    const initial = enabled();
    const box = d.querySelector("#models input:not(:checked)");
    if (box) {
      box.click();
      assert.equal(enabled(), initial + 1);
      box.click();
    }
    for (const horizon of [1, Math.ceil(sample.horizon / 2), sample.horizon]) {
      $("step").value = String(horizon);
      $("step").oninput();
      assert.ok($("stepLabel").textContent.includes(String(horizon)));
      for (const opt of $("sort").options) {
        $("sort").value = opt.value;
        $("sort").onchange();
        let previous = null;
        for (const row of $("rows").rows) {
          const model = sample.models.find(m => m.label === row.cells[0].textContent);
          assert.ok(model);
          const shown = Number(row.cells[3].textContent);
          assert.ok(Math.abs(shown - model.curve[horizon - 1]) < 0.000051);
          const value = opt.value === "at" ? model.curve[horizon - 1] : model[opt.value];
          if (previous !== null) {
            assert.ok(opt.value === "valid" ? previous >= value : previous <= value);
          }
          previous = value;
        }
      }
    }
    width(310);
    $("step").oninput();
    assert.doesNotMatch(svg.outerHTML, /NaN|Infinity|undefined/);
  }
});

test("the two primary comparisons are readable without running page scripts", t => {
  const { d, $ } = report("study.html", t);
  const data = JSON.parse($("studyData").textContent);
  const rows = d.querySelectorAll("noscript tbody tr");
  assert.equal(rows.length, 2);
  for (const [index, prefix] of ["compute_transfer", "observed"].entries()) {
    const link = rows[index].querySelector("th a");
    assert.equal(link.getAttribute("href"), prefix + "_test.csv");
    const [primary] = data[prefix + "_test"];
    assert.equal(primary.status, "ok");
    const fields = ["mean_spearman", "speed_mean_spearman", "p_two_sided"];
    assert.deepEqual([...rows[index].querySelectorAll("td")].map(cell => cell.textContent),
      fields.map(key => primary[key].toFixed(key === "p_two_sided" ? 5 : 3)));
  }
  assert.equal(d.querySelectorAll("script[src],link[rel=stylesheet],img[src^=http]").length, 0);
});

test("study deep links and unknown sections", t => {
  const { w, d, $ } = report("study.html", t);
  w.location.hash = "observed";
  w.eval(d.scripts[1].textContent);
  const current = () => d.querySelector("#tabs [aria-pressed=true]").dataset.page;
  assert.equal(current(), "observed");
  assert.equal($("metric").value, "one_step_mse");
  for (const [id, page] of [["deployment","deployment"], ["long","long"], ["unknown","time"], ["constructor","time"]]) {
    w.location.hash = id;
    w.dispatchEvent(new w.HashChangeEvent("hashchange"));
    assert.equal(current(), page);
  }
});

test("study sorting preserves focus, rows, unrounded values and accessible names", t => {
  const { w, d, $ } = report("study.html", t);
  w.eval(d.scripts[1].textContent);
  const grid = $("table");
  assert.equal(grid.caption.textContent, $("title").textContent);
  assert.equal(grid.parentElement.getAttribute("aria-labelledby"), grid.caption.id);
  assert.equal(grid.parentElement.tabIndex, 0);
  for (const option of d.querySelectorAll("label select")) {
    assert.equal(option.closest("label").htmlFor, option.id);
  }
  const rows = [...grid.tBodies[0].rows];
  const headers = [...grid.tHead.rows[0].cells];
  assert.ok(headers.every(th => th.scope === "col"));
  for (const header of headers.slice(1)) {
    const button = header.firstChild;
    assert.equal(button.type, "button");
    button.focus();
    for (let i=0; i<2; i++) {
      button.click();
      assert.equal(d.activeElement, button);
      assert.equal(grid.tHead.rows[0].cells[header.cellIndex], header);
      assert.ok($("sortStatus").textContent.includes(button.textContent));
      const dir = header.getAttribute("aria-sort") === "ascending" ? 1 : -1;
      const now = [...grid.tBodies[0].rows];
      assert.ok(now.every(row => rows.includes(row)));
      const numeric = now.map(r => Number(r.cells[header.cellIndex].dataset.value));
      assert.ok(numeric.every(Number.isFinite));
      assert.deepEqual([...numeric].sort((a,b) => dir*(a-b)), numeric);
    }
  }
  d.querySelector(".skip").click();
  assert.equal(d.activeElement, $("title"));
});

test("rank chart matches all targets and the two independent speed comparisons", t => {
  const { w, d, $ } = report("study.html", t);
  const data = JSON.parse($("studyData").textContent);
  w.eval(d.scripts[1].textContent);
  const choose = (key, value) => {
    $(key).value = String(value);
    assert.ok($(key).selectedIndex >= 0);
    $(key).onchange();
  };
  for (const observed of [false, true]) {
    const page = observed ? "observed" : "transfer";
    d.querySelector('[data-page="'+page+'"]').click();
    assert.ok(d.title.includes(observed ? "真实观测" : "跨系统排名"));
    const cap = observed ? "stationBudget" : "transferBudget";
    const file = observed ? "observed" : "compute_transfer";
    const pool = observed ? "stationPool" : "pool";
    const mode = observed ? "observedMode" : "transferMode";
    for (const budget of ["4s", "8s", "16ep"]) {
      choose(cap, budget);
      for (const size of [9,10]) {
        choose(pool,size);
        for (const metric of ["one_step_mse", "valid_steps", "rollout_rmse"]) {
          choose("metric",metric);
          const links = data[file+"_correlations"].filter(r =>
            r.models===size && r.metric===metric && r.budget===budget);
          const panel = $("comparison");
          assert.equal(panel.hidden,false);
          assert.equal(panel.querySelectorAll(".rank-track").length,observed?3:6);
          const match = (selector, field) => {
            const dots = [...panel.querySelectorAll(selector)];
            assert.equal(dots.length,links.length);
            dots.forEach((point,i) => {
              const v = parseFloat(point.style.left);
              assert.ok(v>=0 && v<=100);
              assert.ok(Math.abs(v/50-1-links[i][field]) < 1e-6);
            });
          };
          match(".quality-mark","spearman");
          match(".speed-mark","speed_spearman");
          match(".whisker","seed_bootstrap_low");
          const card=panel.querySelector(".supplement");
          assert.equal(!!card,size===9);
          if (card) {
            const line = data.transfer_sensitivity.find(r => r.study===(observed?"measured":"simulated") &&
              r.metric===metric && r.budget===budget);
            assert.ok(Math.abs(Number(card.querySelector("strong").textContent)-line.difference)<0.00051);
            assert.equal(card.querySelector("a").download,"transfer_sensitivity.csv");
          }
          assert.doesNotMatch(panel.textContent,/undefined|NaN|Infinity/);
        }
      }
    }
    choose(mode,"positions");
    assert.equal($("comparison").hidden,true);
    assert.equal($("comparison").childElementCount,0);
  }
});

test("research tables, budgets, paired comparisons and alternative policies", t => {
  const { w, d, $ } = report("study.html", t);
  const data = JSON.parse($("studyData").textContent);
  w.eval(d.scripts[1].textContent);
  const view = () => [...$("table").tBodies[0].rows];
  const options = key => Array.from($(key).options, o => o.value);
  const select = (key, value) => {
    const box = $(key);
    box.value = String(value);
    assert.ok(box.selectedIndex >= 0, key + " selection " + value);
    box.onchange();
  };
  function validate(page) {
    const columns = $("table").tHead.rows[0].cells.length;
    assert.ok(columns >= 3);
    assert.equal(d.querySelectorAll("th[aria-sort]").length, 1);
    assert.ok(view().length || (page === "time" && $("unit").textContent.startsWith("0 /")));
    for (const row of view()) {
      assert.equal(row.cells.length, columns);
      assert.doesNotMatch(row.textContent, /undefined|NaN|Infinity/);
      if (!["cost", "picked", "prospective", "deployment"].includes(page)) {
        assert.ok(!row.textContent.includes("—"));
      }
    }
    assert.equal(d.querySelectorAll("#tabs [aria-pressed=true]").length, 1);
    for (const key of ["unit", "explain", "pairText"]) {
      assert.doesNotMatch($(key).textContent, /undefined|NaN|Infinity/);
    }
    const filename = $("file").download;
    assert.ok(fs.existsSync(path.join(__dirname, "..", "docs", "results", filename)));
  }
  assert.equal($("tabs").children.length, 11);
  for (const btn of $("tabs").children) {
    btn.click();
    const page = btn.dataset.page;
    assert.equal(w.location.hash, "#" + page);
    validate(page);
    const fields = Array.from($("controls").querySelectorAll("select"), e => e.id);
    for (const key of fields) {
      if (!$(key)) continue;
      for (const value of options(key)) {
        select(key, value);
        validate(page);
      }
    }
    if (page === "time") {
      for (const batch of ["", "repeat_"]) {
        select("session", batch);
        assert.equal($("file").download, batch + "timed.csv");
        validate(page);
        for (const left of options("left")) {
          select("left", left);
          for (const right of options("right")) {
            select("right", right);
            assert.notEqual(left, right);
            assert.ok($("pairText").textContent.includes(data.labels[left]));
            assert.ok($("pairText").textContent.includes(data.labels[right]));
          }
        }
      }
    }
    if (page === "preferences") {
      for (const k of [0.2, 1.5, 5]) {
        select("k", k);
        select("preferenceBudget", "16ep");
        for (const rule of ["joint", "rate", "fixed", "mac_limited"]) {
          select("policy", rule);
          validate(page);
          assert.equal(view().length, 10);
          assert.equal(view()[0].cells.length, rule === "fixed" ? 9 : 11);
        }
        for (const budget of ["2s", "4s", "8s"]) {
          select("preferenceBudget", budget);
          for (const variant of ["fixed", "tuned"]) {
            select("deadlinePolicy", variant);
            validate(page);
            assert.equal($("file").download, "timed_search.csv");
            assert.equal($("pair").hidden, variant === "fixed");
            const expected = data.timed_search.filter(r => r.k === k && r.budget === budget && r.policy === variant);
            assert.equal(view().length, 10);
            assert.equal(view()[0].cells.length, variant === "fixed" ? 9 : 11);
            const best = Math.min(...expected.map(r => r.rollout_rmse_mean));
            assert.equal(view()[0].cells[1].textContent, best.toFixed(4));
          }
          for (const left of options("left")) {
            select("left", left);
            const right = $("right").value;
            const pair = data.timed_search_pairwise.find(r => r.k === k && r.budget === budget &&
              [r.model, r.reference].includes(left) && [r.model, r.reference].includes(right));
            const wins = pair.model === left ? pair.wins : pair.losses;
            assert.ok($("pairText").textContent.includes(data.labels[left]));
            assert.ok($("pairText").textContent.includes("。"+wins+" 胜，"));
          }
        }
      }
    }
    if (page === "scale") {
      for (const k of [0.2, 1.5, 5]) {
        select("k", k);
        for (const mode of ["updates", "epochs", "horizon"]) {
          select("scaleView", mode);
          for (const amount of options(mode)) {
            select(mode, amount);
            for (const metric of options("metric")) {
              select("metric", metric);
              validate(page);
              const file = mode === "horizon" ? "scale_long.csv" : "scaling.csv";
              assert.equal($("file").download, file);
            }
          }
        }
      }
    }
    if (page === "picked") {
      for (const k of [0.2, 1.5, 5]) {
        select("k", k);
        for (const cap of ["open", "64g", "512g", "4096g", "8s", "32s", "128s", "512s", "1024t", "8192t", "65536t"]) {
          select("selectionLimit", cap);
          validate(page);
          assert.equal(view().length, 10);
          const file = cap === "open" ? "selected" : cap.endsWith("g") ? "capped" : cap.endsWith("t") ? "search" : "time_selected";
          assert.equal(view()[0].cells.length, file === "search" ? 14 : 12);
          assert.equal($("file").download, file + ".csv");
          if (!$("unit").textContent.startsWith("0 /")) {
            assert.equal(view().filter(r => r.textContent.includes("—")).length, 1);
          }
        }
      }
    }
    if (page === "deployment") {
      let count = 0;
      for (const k of [0.2, 1.5, 5]) {
        select("k", k);
        for (const limit of options("goal")) {
          select("goal", limit);
          for (const rule of ["mean", "all"]) {
            select("criterion", rule);
            for (const workload of options("workload")) {
              select("workload", workload);
              const match = r => r.k === k && r.max_rmse === Number(limit) && r.rule === rule &&
                [r.device, r.batch, r.paths].join("/") === workload;
              for (const type of ["folds", "plan"]) {
                select("resultType", type);
                validate(page);
                const isPlan = type === "plan";
                const file = isPlan ? "deployment_plans" : "deployment";
                assert.equal($("file").download, file + ".csv");
                assert.equal($("extraFile").hidden, false);
                assert.equal($("extraFile").download, isPlan ? "deployment_latency.csv" : "deployment_seeds.csv");
                assert.equal(view().length, 10);
                const expected = data[file].filter(match);
                const key = isPlan ? "expected_total_s" : "total_s_mean";
                let previous = 0;
                for (const line of view()) {
                  const r = expected.find(r => data.labels[r.model] === line.cells[0].textContent);
                  const v = r[key];
                  assert.equal(line.cells[1].textContent, v === null ? "—" : v.toFixed(2));
                  assert.ok((v ?? Infinity) >= previous);
                  previous = v ?? Infinity;
                  if (!isPlan) {
                    assert.equal(line.cells[2].textContent, r.runs + " / 6");
                    assert.equal(line.cells[3].textContent, r.hits + " / 6");
                  }
                }
                const empty = k === 5 && Number(limit) === 1.71 && rule === "all";
                assert.equal($("unit").textContent.includes("无合格"), empty);
                if (isPlan && !empty) {
                  const best = expected.find(r => r.chosen === 1);
                  assert.ok($("unit").textContent.includes(data.labels[best.model]));
                  for (const trial of data.deployment_latency.filter(match)) {
                    assert.ok($("unit").textContent.includes(data.labels[trial.model]));
                  }
                }
                count++;
              }
            }
          }
        }
      }
      assert.equal(count, 144);
    }
    if (page === "cost") {
      select("mode", "sequence");
      assert.equal($("session"), null);
      for (const size of options("profile")) {
        select("profile", size);
        for (const batch of [1, 128]) {
          select("forecastBatch", batch);
          for (const steps of [50, 500]) {
            select("forecastSteps", steps);
            validate(page);
            assert.equal(view().length, size === "width64" ? 12 : 9);
            assert.equal($("file").download, "rollout_cost.csv");
          }
        }
      }
      select("mode", "quality");
      assert.equal($("session"), null);
      for (const size of options("profile")) {
        select("profile", size);
        for (const horizon of [50, 500]) {
          select("forecastSteps", horizon);
          for (const metric of ["rmse", "valid_steps"]) {
            select("qualityMetric", metric);
            validate(page);
            assert.equal($("file").download, "rollout_quality.csv");
            assert.equal(view().length, size === "width64" ? 12 : 9);
            const expected = data.rollout_quality.filter(r => r.size === size && r.horizon === horizon);
            for (const line of view()) {
              const record = expected.find(r => data.labels[r.model] === line.cells[0].textContent);
              for (const [index, device] of [[5, "cpu"], [6, "xpu"]]) {
                assert.equal(line.cells[index].textContent, record[device + "_" + metric + "_frontier"] ? "是" : "否");
              }
            }
          }
        }
      }
      select("mode", "single");
      assert.ok($("session"));
    }
    if (page === "transfer") {
      for (const budget of options("transferBudget")) {
        select("transferBudget", budget);
        const matched = budget !== "width";
        for (const size of matched ? [9, 10] : [10]) {
          if (matched) select("pool", size);
          for (const mode of options("transferMode")) {
            select("transferMode", mode);
            if (mode === "scores") {
              for (const task of options("transferTask")) {
                select("transferTask", task);
                validate(page);
                assert.equal(view().length, size);
                assert.equal($("file").download, "compute_transfer.csv");
                assert.equal($("extraFile").hidden, true);
                const rows = data.compute_transfer.filter(r => r.task === task && r.budget === budget &&
                  (size === 10 || r.model !== "linear"));
                const best = rows.sort((a, b) => a.one_step_mse_mean - b.one_step_mse_mean)[0];
                assert.equal(view()[0].cells[0].textContent, data.labels[best.model]);
              }
              continue;
            }
            for (const metric of options("metric")) {
              select("metric", metric);
              validate(page);
              assert.equal(view().length, mode === "relation" ? 6 : size);
              assert.equal($("extraFile").hidden, matched);
              if (!matched) {
                assert.ok(fs.existsSync(path.join(__dirname, "..", "docs", "results", $("extraFile").download)));
              }
              assert.equal($("unit").textContent.includes("标签置换"),
                budget === "8s" && metric === "one_step_mse" && size === 9);
              if (mode === "positions") {
                assert.equal(view()[0].cells.length, matched ? 9 : 8);
                if (!matched && metric === "one_step_mse") {
                  const leader = view().find(row => row.cells[0].textContent === data.labels.ssm);
                  for (const cell of [...leader.cells].slice(2)) assert.equal(cell.textContent, "1.0");
                }
              }
            }
          }
        }
      }
    }
    if (page === "prospective") {
      for (const target of ["henon", "rossler", "mackey_glass"]) {
        select("target", target);
        for (const type of ["policies", "models"]) {
          select("which", type);
          validate(page);
          assert.equal(view().length, type === "policies" ? 5 : 10);
          const file = "prospective_" + type;
          assert.equal($("file").download, file + ".csv");
          assert.equal(view().filter(r => r.textContent.includes("—")).length, type === "policies" ? 1 : 0);
          const subset = data[file].filter(r => r.system === target);
          const best = Math.min(...subset.map(r => r.rollout_rmse_mean));
          assert.equal(view()[0].cells[1].textContent, best.toFixed(4));
        }
        select("which", "paths");
        for (const metric of options("pathMetric")) {
          select("pathMetric", metric);
          validate(page);
          assert.equal($("file").download, "transfer_paths.csv");
          assert.equal(view().length, 12);
          assert.equal(view()[0].cells.length, 6);
          assert.equal($("legend").hidden, metric.startsWith("prediction"));
          if (metric.startsWith("prediction")) {
            const mean = view().find(row => row.cells[0].textContent === "训练均值");
            for (const cell of [...mean.cells].slice(1)) assert.equal(Number(cell.textContent), 0);
          }
        }
      }
    }
    if (page === "observed") {
      for (const mode of options("observedMode")) {
        select("observedMode", mode);
        if (mode === "policies") {
          assert.equal($("stationBudget"), null);
          for (const station of options("station")) {
            select("station", station);
            validate(page);
            assert.equal(view().length, 4);
            assert.equal($("file").download, "observed_policies.csv");
            assert.equal($("extraFile").download, "observed_choices.csv");
            const caps = view().map(r => Number(r.cells[6].textContent)).sort((a,b)=>a-b);
            assert.deepEqual(caps, [24,24,24,72]);
          }
          continue;
        }
        for (const budget of options("stationBudget")) {
          select("stationBudget", budget);
          if (mode === "scores" || mode === "resources") {
            for (const station of options("station")) {
              select("station", station);
              validate(page);
              assert.equal(view().length, mode === "scores" ? 13 : 10);
              assert.equal($("file").download, "observed.csv");
              assert.equal($("extraFile").download, "observed_controls.csv");
              const metric = data.observed.filter(r => r.task === station && r.budget === budget)
                .map(r => r.one_step_mse_mean);
              if (mode === "scores") {
                metric.push(...data.observed_controls.filter(r => r.task === station).map(r => r.one_step_mse));
                assert.ok(view().some(r => r.cells[0].textContent === "窗口均值"));
              }
              const shown = Number(view()[0].cells[1].textContent);
              assert.ok(Math.abs(shown - Math.min(...metric)) < .000051);
            }
          } else {
            for (const size of [9,10]) {
              select("stationPool", size);
              for (const metric of options("metric")) {
                select("metric", metric);
                validate(page);
                assert.equal(view().length, mode === "relation" ? 3 : size);
                assert.ok($("unit").textContent.includes("3 个真实测站"));
                assert.equal($("unit").textContent.includes("标签置换"),
                  budget === "8s" && metric === "one_step_mse" && size === 9);
                assert.equal($("extraFile").hidden, true);
                assert.equal($("file").download, mode === "relation" ? "observed_correlations.csv" : "observed_ranks.csv");
              }
            }
          }
        }
      }
    }
    if (page === "long") {
      select("metric", "valid_through_horizon");
      for (const threshold of [0.1, 0.3, 0.5]) {
        select("threshold", threshold);
        validate(page);
      }
    }
    const count = $("table").tHead.rows[0].cells.length;
    for (let i = 1; i < count; i++) {
      const th = () => $("table").tHead.rows[0].cells[i];
      th().firstChild.click();
      validate(page);
      const order = th().getAttribute("aria-sort");
      th().firstChild.click();
      validate(page);
      assert.notEqual(th().getAttribute("aria-sort"), order);
    }
  }
});
