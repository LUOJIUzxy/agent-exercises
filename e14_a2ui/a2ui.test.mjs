import assert from "node:assert/strict";
import { test } from "node:test";

import { actionMessage, apply, edit, emptyState, resolve, tree } from "./a2ui.mjs";

const CATALOG_ID = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json";
const booking = [
  { version: "1.0", createSurface: { surfaceId: "booking", catalogId: CATALOG_ID } },
  {
    version: "1.0",
    updateComponents: {
      surfaceId: "booking",
      components: [
        { id: "root", component: "Card", child: "form" },
        { id: "form", component: "Column", children: ["title", "name", "when", "book"] },
        { id: "title", component: "Text", text: "Book a table" },
        { id: "name", component: "TextField", label: "Name", value: { "@path": "/booking/name" } },
        { id: "when", component: "DateTimeInput", label: "When", value: { "@path": "/booking/when" }, enableDate: true, enableTime: true },
        { id: "book_label", component: "Text", text: "Book" },
        {
          id: "book",
          component: "Button",
          child: "book_label",
          variant: "primary",
          action: { event: { name: "submitBooking", context: { name: { "@path": "/booking/name" }, when: { "@path": "/booking/when" }, source: "card" } } },
        },
      ],
    },
  },
  { version: "1.0", updateDataModel: { surfaceId: "booking", path: "/booking", value: { name: "Ada", when: "2026-12-05T19:30" } } },
];
const render = (messages) => messages.reduce(apply, emptyState());

test("the three messages produce a tree rooted at the card", () => {
  const { root, problems } = tree(render(booking).surfaces.booking);

  assert.deepEqual(problems, []);
  assert.equal(root.type, "Card");
  assert.deepEqual(root.children[0].children.map((c) => [c.id, c.type]), [["title", "Text"], ["name", "TextField"], ["when", "DateTimeInput"], ["book", "Button"]]);
});

test("a bound value is read from the data model and a literal is left alone", () => {
  const model = render(booking).surfaces.booking.dataModel;

  assert.equal(resolve({ "@path": "/booking/name" }, model), "Ada");
  assert.equal(resolve("Book a table", model), "Book a table");
  assert.equal(resolve({ "@path": "/booking/missing" }, model), undefined);
});

test("nothing is drawn until a root component has arrived", () => {
  const early = render(booking.slice(0, 1));

  assert.equal(tree(early.surfaces.booking).root, null);
});

test("pressing the button sends the bound values as they are now", () => {
  let state = render(booking);
  state = edit(state, "booking", { "@path": "/booking/name" }, "Grace");

  const sent = actionMessage(state.surfaces.booking, "book", new Date("2026-11-26T10:00:00Z"));

  assert.deepEqual(sent, {
    version: "1.0",
    action: {
      name: "submitBooking",
      surfaceId: "booking",
      sourceComponentId: "book",
      timestamp: "2026-11-26T10:00:00.000Z",
      context: { name: "Grace", when: "2026-12-05T19:30", source: "card" },
    },
  });
});

test("a component the app does not have becomes a placeholder and is reported", () => {
  const withMap = [
    ...booking,
    {
      version: "1.0",
      updateComponents: {
        surfaceId: "booking",
        components: [
          { id: "form", component: "Column", children: ["title", "map", "name", "when", "book"] },
          { id: "map", component: "SeatMap", rows: 4, seatsPerRow: 6, value: { "@path": "/booking/seat" } },
        ],
      },
    },
  ];

  const { root, problems } = tree(render(withMap).surfaces.booking);
  const form = root.children[0];

  assert.deepEqual(problems, [{ code: "UNKNOWN_COMPONENT", detail: "SeatMap (id map)" }]);
  assert.equal(form.children[1].unsupported, true);
  assert.deepEqual(form.children.map((c) => c.id), ["title", "map", "name", "when", "book"]); // the rest still renders
});

test("a child id that never arrives and a cycle are reported, not thrown", () => {
  const broken = render([
    booking[0],
    { version: "1.0", updateComponents: { surfaceId: "booking", components: [
      { id: "root", component: "Column", children: ["ghost", "loop"] },
      { id: "loop", component: "Card", child: "root" },
    ] } },
  ]);

  assert.deepEqual(tree(broken.surfaces.booking).problems.map((p) => p.code), ["MISSING_COMPONENT", "CYCLE"]);
});

test("a malformed message and an update for an unknown surface are recorded as problems", () => {
  const state = render([{ version: "0.8", surfaceUpdate: {} }, { version: "1.0", updateComponents: { surfaceId: "nope", components: [] } }]);

  assert.deepEqual(state.problems.map((p) => p.code), ["BAD_MESSAGE", "UNKNOWN_SURFACE"]);
});

test("deleting a surface removes it", () => {
  const state = render([...booking, { version: "1.0", deleteSurface: { surfaceId: "booking" } }]);

  assert.deepEqual(state.surfaces, {});
});
