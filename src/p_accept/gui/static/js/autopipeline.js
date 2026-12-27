// AutoPipeline view renderer for P-Accept v4.2 GUI.
// Safe DOM construction only: zero innerHTML, textContent everywhere.

export function renderAutoPipelineView(host, apState, deps) {
  const { el, t, actions } = deps;
  const nodes = [
    _buildHeaderCard(el, t, actions, apState),
    _buildInitCard(el, t, actions, apState),
    _buildRunsListCard(el, t, actions, apState),
  ];
  if (apState.selected) {
    nodes.push(_buildSelectedRunCard(el, t, actions, apState));
  }
  const frag = document.createDocumentFragment();
  for (const node of nodes) {
    if (node) frag.appendChild(node);
  }
  host.replaceChildren(frag);
}

function _buildHeaderCard(el, t, actions, apState) {
  return el("section", { class: "card ap-card" }, [
    el("div", { class: "ap-head-row" }, [
      el("div", null, [
        el("h2", { class: "section-title", text: t("apTitle") }),
        el("p", { class: "section-sub", text: t("apSubtitle") }),
      ]),
      el("button", {
        type: "button",
        class: "btn-secondary",
        disabled: apState.busy,
        text: t("apBtnRefresh"),
        onclick: actions.refreshRuns,
      }),
    ]),
  ]);
}

function _buildInitCard(el, t, actions, apState) {
  const dirInput = el("input", {
    type: "text",
    id: "ap-init-dir",
    value: apState.draftDir || "autopipeline_run",
    placeholder: "my_research_run",
  });
  const topicInput = el("input", {
    type: "text",
    id: "ap-init-topic",
    value: apState.draftTopic || "",
    placeholder: "Efficient Attention Mechanisms",
  });
  const venueInput = el("input", {
    type: "text",
    id: "ap-init-venue",
    value: apState.draftVenue || "ICLR",
    placeholder: "ICLR",
  });
  const form = el("form", {
    class: "ap-init-form",
    onsubmit: (ev) => {
      ev.preventDefault();
      apState.draftDir = dirInput.value.trim();
      apState.draftTopic = topicInput.value.trim();
      apState.draftVenue = venueInput.value.trim();
      actions.initRun(apState.draftDir, apState.draftTopic, apState.draftVenue);
    },
  }, [
    el("div", { class: "field" }, [el("label", { for: "ap-init-dir", text: t("apRunDirLabel") }), dirInput]),
    el("div", { class: "field" }, [el("label", { for: "ap-init-topic", text: t("apTopicLabel") }), topicInput]),
    el("div", { class: "ap-row-actions" }, [
      el("div", { class: "field ap-venue-field" }, [el("label", { for: "ap-init-venue", text: t("apVenueLabel") }), venueInput]),
      el("button", { type: "submit", class: "btn-primary", disabled: apState.busy, text: t("apBtnInit") }),
    ]),
  ]);
  return el("section", { class: "card ap-card" }, [
    el("h3", { class: "ap-subheading", text: t("apInitSection") }),
    form,
  ]);
}

function _buildRunsListCard(el, t, actions, apState) {
  const runs = apState.runs || [];
  if (!runs.length) {
    return el("section", { class: "card ap-card" }, [
      el("h3", { class: "ap-subheading", text: t("apRunsHeading") }),
      el("p", { class: "section-sub", text: t("apNoRuns") }),
    ]);
  }
  const items = runs.map((run) => {
    const active = apState.selectedId === run.run_id;
    return el("button", {
      type: "button",
      class: active ? "ap-run-row active" : "ap-run-row",
      onclick: () => actions.selectRun(run.run_id),
    }, [
      el("span", { class: "ap-run-id num", text: run.run_id }),
      el("span", { class: "ap-run-topic", text: run.topic || run.run_dir }),
      el("span", { class: `ap-status-pill status-${run.status}`, text: `${run.status} (${run.completed_count}/${run.total_stages})` }),
    ]);
  });
  return el("section", { class: "card ap-card" }, [
    el("h3", { class: "ap-subheading", text: t("apRunsHeading") }),
    el("div", { class: "ap-runs-list" }, items),
  ]);
}

function _buildSelectedRunCard(el, t, actions, apState) {
  const run = apState.selected;
  const stageChips = _buildStageChips(el, run);
  const gateChips = _buildGateChips(el, run);
  const repairNode = run.repair_ticket ? _buildRepairBanner(el, t, run.repair_ticket) : null;
  const pruneControls = run.current_stage === "S2_CODE_PREP" ? _buildPruneForm(el, t, actions, apState) : null;
  const histNode = _buildHistoryList(el, t, run.p_accept_history || []);
  const ledgerNode = _buildLedgerList(el, t, run.ledger_tail || []);
  const hasReport = Boolean(apState.activeReportId);

  return el("section", { class: "card ap-card" }, [
    el("div", { class: "ap-head-row" }, [
      el("div", null, [
        el("h3", { class: "ap-subheading", text: `${run.run_id} · ${run.venue || "-"}` }),
        el("div", { class: "section-sub num", text: `${run.status} · ${run.current_stage}` }),
      ]),
      el("div", { class: "ap-btn-group" }, [
        el("button", { type: "button", class: "btn-primary", disabled: apState.busy, text: t("apBtnAdvance"), onclick: () => actions.advanceRun(run.run_id) }),
        el("button", { type: "button", class: "btn-secondary", disabled: apState.busy || !run.candidate_pdf_ready, text: t("apBtnHandoff"), onclick: () => actions.handoffRun(run.run_id) }),
        el("button", { type: "button", class: "btn-secondary", disabled: apState.busy || !hasReport, text: t("apBtnIngest"), onclick: () => actions.ingestReport(run.run_id) }),
      ]),
    ]),
    repairNode,
    pruneControls,
    el("h4", { class: "ap-mini-head", text: t("apStagesHeading") }),
    el("div", { class: "ap-chip-grid" }, stageChips),
    el("h4", { class: "ap-mini-head", text: t("apGatesHeading") }),
    el("div", { class: "ap-chip-grid" }, gateChips),
    run.pruned_components?.length
      ? el("div", { class: "ap-meta-line" }, [
          el("strong", { text: `${t("apPrunedHeading")}: ` }),
          el("span", { text: run.pruned_components.join(", ") }),
        ])
      : null,
    histNode,
    ledgerNode,
  ]);
}

function _buildStageChips(el, run) {
  const completed = new Set(run.completed_stages || []);
  return (run.stage_order || []).map((sid) => {
    const cls = completed.has(sid) ? "ap-chip done" : sid === run.current_stage ? "ap-chip current" : "ap-chip";
    return el("span", { class: cls, text: sid });
  });
}

function _buildGateChips(el, run) {
  const entries = Object.entries(run.gate_receipts || {});
  if (!entries.length) return [el("span", { class: "section-sub", text: "-" })];
  return entries.map(([gid, rec]) =>
    el("span", { class: rec.passed ? "ap-chip done" : "ap-chip fail", text: `${gid}: ${rec.code}` })
  );
}

function _buildRepairBanner(el, t, ticket) {
  return el("div", { class: "banner warn ap-repair-banner" }, [
    el("strong", { text: `${t("apRepairHeading")} (${ticket.gate_code} → ${ticket.target_stage})` }),
    el("div", { text: (ticket.reasons || []).join(" · ") }),
  ]);
}

function _buildPruneForm(el, t, actions, apState) {
  const runId = apState.selected.run_id;
  const busy = apState.busy;
  const nameIn = el("input", { type: "text", placeholder: "aux_regularizer" });
  const reasonIn = el("input", { type: "text", placeholder: "Degraded 3/5 ablation metrics" });
  return el("form", {
    class: "ap-prune-form",
    onsubmit: (ev) => {
      ev.preventDefault();
      if (nameIn.value.trim()) actions.pruneComponent(runId, nameIn.value.trim(), reasonIn.value.trim());
    },
  }, [
    el("div", { class: "field" }, [el("label", { text: t("apPruneNameLabel") }), nameIn]),
    el("div", { class: "field" }, [el("label", { text: t("apPruneReasonLabel") }), reasonIn]),
    el("button", { type: "submit", class: "btn-secondary", disabled: busy, text: t("apBtnPrune") }),
  ]);
}

function _buildHistoryList(el, t, history) {
  if (!history.length) return null;
  const rows = history.map((h) =>
    el("li", { class: "num", text: `r${h.round}: ${(Number(h.p_accept) * 100).toFixed(1)}% · ${h.tier_key} · ${h.decision}` })
  );
  return el("div", null, [
    el("h4", { class: "ap-mini-head", text: t("apHistoryHeading") }),
    el("ul", { class: "ap-compact-list" }, rows),
  ]);
}

function _buildLedgerList(el, t, tail) {
  if (!tail.length) return null;
  const rows = tail.slice(-10).reverse().map((rec) =>
    el("li", { class: "num", text: `${rec.event} · ${rec.timestamp || ""}` })
  );
  return el("div", null, [
    el("h4", { class: "ap-mini-head", text: t("apLedgerHeading") }),
    el("ul", { class: "ap-compact-list" }, rows),
  ]);
}
