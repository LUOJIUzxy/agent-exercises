// The part of an A2UI v1.0 renderer that has nothing to do with React: applying the agent's
// messages, resolving data bindings, building the component tree, and making the action
// message a button sends back. page.html inlines this file and draws the tree with React.

export const CATALOG = ["Text", "Card", "Row", "Column", "TextField", "DateTimeInput", "Button", "ChoicePicker", "CheckBox", "Divider"];

export function emptyState() {
  return { surfaces: {}, problems: [] };
}

function setAtPointer(model, pointer, value) {
  if (pointer === "/" || pointer === "" || pointer === undefined) return value === null ? {} : value;
  const keys = pointer.split("/").slice(1);
  const root = { ...model };
  let node = root;
  keys.slice(0, -1).forEach((key) => {
    node[key] = { ...(node[key] ?? {}) };
    node = node[key];
  });
  if (value === null) delete node[keys.at(-1)];
  else node[keys.at(-1)] = value;
  return root;
}

export function getAtPointer(model, pointer) {
  return pointer.split("/").slice(1).reduce((node, key) => (node == null ? undefined : node[key]), model);
}

/** Apply one agent-to-renderer message. Returns a new state; never throws on bad input. */
export function apply(state, message) {
  const next = { surfaces: { ...state.surfaces }, problems: [...state.problems] };
  const kinds = ["createSurface", "updateComponents", "updateDataModel", "deleteSurface"].filter((k) => k in message);
  if (message.version !== "1.0" || kinds.length !== 1) {
    next.problems.push({ code: "BAD_MESSAGE", detail: JSON.stringify(message).slice(0, 80) });
    return next;
  }
  const kind = kinds[0];
  const body = message[kind];
  const surface = next.surfaces[body.surfaceId];
  if (kind === "createSurface") {
    next.surfaces[body.surfaceId] = { id: body.surfaceId, catalogId: body.catalogId, components: {}, dataModel: body.dataModel ?? {} };
    for (const c of body.components ?? []) next.surfaces[body.surfaceId].components[c.id] = c;
  } else if (kind === "deleteSurface") {
    delete next.surfaces[body.surfaceId];
  } else if (!surface) {
    next.problems.push({ code: "UNKNOWN_SURFACE", detail: body.surfaceId });
  } else if (kind === "updateComponents") {
    const components = { ...surface.components };
    for (const c of body.components ?? []) components[c.id] = c;
    next.surfaces[body.surfaceId] = { ...surface, components };
  } else {
    next.surfaces[body.surfaceId] = { ...surface, dataModel: setAtPointer(surface.dataModel, body.path ?? "/", body.value ?? null) };
  }
  return next;
}

/** A literal stays as it is; {"@path": "/a/b"} is read from the surface's data model. */
export function resolve(value, model) {
  if (value && typeof value === "object" && "@path" in value) return getAtPointer(model, value["@path"]);
  if (value && typeof value === "object" && !Array.isArray(value)) {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, resolve(v, model)]));
  }
  return value;
}

/**
 * The surface as a tree starting at "root", or null until a root exists. A component whose
 * type is not in the catalog becomes {unsupported: true}. A2UI v1.0 does not say what a
 * renderer should do in that case, so showing a placeholder and reporting it is this
 * renderer's own choice.
 */
export function tree(surface, catalog = CATALOG) {
  const problems = [];
  const build = (id, seen) => {
    const c = surface.components[id];
    if (!c) {
      problems.push({ code: "MISSING_COMPONENT", detail: id });
      return null;
    }
    if (seen.has(id)) {
      problems.push({ code: "CYCLE", detail: id });
      return null;
    }
    const childIds = [...(Array.isArray(c.children) ? c.children : []), ...(typeof c.child === "string" ? [c.child] : [])];
    const children = childIds.map((child) => build(child, new Set([...seen, id]))).filter(Boolean);
    if (!catalog.includes(c.component)) {
      problems.push({ code: "UNKNOWN_COMPONENT", detail: `${c.component} (id ${id})` });
      return { id, type: c.component, unsupported: true, props: c, children };
    }
    return { id, type: c.component, props: c, children };
  };
  const root = surface.components.root ? build("root", new Set()) : null;
  return { root, problems };
}

/** What the renderer sends to the agent when a Button with an event action is pressed. */
export function actionMessage(surface, componentId, now = new Date()) {
  const event = surface.components[componentId]?.action?.event;
  if (!event) return null;
  return {
    version: "1.0",
    action: {
      name: event.name,
      surfaceId: surface.id,
      sourceComponentId: componentId,
      timestamp: now.toISOString(),
      context: resolve(event.context ?? {}, surface.dataModel),
    },
  };
}

/** Write a user edit into the local data model, for a component bound with {"@path": ...}. */
export function edit(state, surfaceId, binding, value) {
  if (!binding || typeof binding !== "object" || !("@path" in binding)) return state;
  return apply(state, { version: "1.0", updateDataModel: { surfaceId, path: binding["@path"], value } });
}
