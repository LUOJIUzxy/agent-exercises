"""Three ordinary MCP servers with six tools each, standing in for a company's tool estate."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

STOCK = {"SKU-101": 40, "SKU-204": 7, "SKU-350": 0, "SKU-412": 125}
PRICES = {"SKU-101": 19.9, "SKU-204": 249.0, "SKU-350": 5.5, "SKU-412": 74.0}
DISTANCES = {("hamburg", "munich"): 612, ("leipzig", "munich"): 360, ("berlin", "hamburg"): 255, ("berlin", "leipzig"): 149}
WAREHOUSES = {"hamburg": "Hamburg-Billbrook", "munich": "Munich-Garching", "leipzig": "Leipzig-Schkeuditz", "berlin": "Leipzig-Schkeuditz"}

DESCRIPTIONS = {
    "calendar": "Team calendar: look up, create, move and cancel meetings and find free time.",
    "inventory": "Warehouse inventory: stock levels, prices, product search and stock reservations.",
    "geo": "Geography: distances and travel times between cities, time zones and nearest warehouses.",
}


def calendar() -> MCPServer:
    server = MCPServer("calendar")
    events = {"EV-1": {"title": "Planning", "date": "2026-12-01", "start": "10:00", "minutes": 60}}

    @server.tool()
    def list_events(date: str) -> list[dict]:
        """List every event on a date given as YYYY-MM-DD, with id, title, start time and length."""
        return [{"id": k, **v} for k, v in events.items() if v["date"] == date]

    @server.tool()
    def get_event(event_id: str) -> dict:
        """Return one event by its id, including title, date, start time and length in minutes."""
        return events[event_id]

    @server.tool()
    def create_event(title: str, date: str, start_time: str, duration_minutes: int, attendees: list[str]) -> str:
        """Create an event. date is YYYY-MM-DD, start_time is HH:MM in 24-hour time, attendees are email addresses."""
        events[f"EV-{len(events) + 1}"] = {"title": title, "date": date, "start": start_time, "minutes": duration_minutes}
        return f"EV-{len(events)}"

    @server.tool()
    def reschedule_event(event_id: str, new_date: str, new_start_time: str) -> str:
        """Move an existing event to a new date (YYYY-MM-DD) and start time (HH:MM). Attendees are notified."""
        events[event_id].update(date=new_date, start=new_start_time)
        return "moved"

    @server.tool()
    def cancel_event(event_id: str, notify_attendees: bool) -> str:
        """Cancel an event. Set notify_attendees to send everyone a cancellation notice."""
        events.pop(event_id)
        return "cancelled"

    @server.tool()
    def find_free_slot(date: str, duration_minutes: int) -> str:
        """Find the first free slot of the given length on a date (YYYY-MM-DD) during working hours."""
        return "14:00"

    return server


def inventory() -> MCPServer:
    server = MCPServer("inventory")

    @server.tool()
    def get_stock(sku: str) -> int:
        """Units currently in stock for a product, identified by its SKU such as SKU-204."""
        return STOCK[sku]

    @server.tool()
    def list_low_stock(threshold: int) -> list[str]:
        """List the SKUs of all products with fewer units in stock than the threshold."""
        return [sku for sku, units in STOCK.items() if units < threshold]

    @server.tool()
    def price_of(sku: str, currency: str) -> float:
        """Unit price of a product in the given three-letter currency code. Only EUR is stored."""
        return PRICES[sku]

    @server.tool()
    def search_products(query: str, max_results: int) -> list[str]:
        """Search product SKUs by a text query and return at most max_results matches."""
        return [sku for sku in STOCK if query.upper() in sku][:max_results]

    @server.tool()
    def reserve_stock(sku: str, quantity: int, order_id: str) -> str:
        """Reserve units of a product for an order. Fails when not enough units are in stock."""
        if STOCK[sku] < quantity:
            raise ToolError(f"only {STOCK[sku]} units of {sku} in stock")
        return f"RES-{order_id}-{sku}"

    @server.tool()
    def release_reservation(reservation_id: str) -> str:
        """Release a stock reservation made earlier so the units become available again."""
        return "released"

    return server


def geo() -> MCPServer:
    server = MCPServer("geo")

    def km(a: str, b: str) -> int:
        return DISTANCES.get((a.lower(), b.lower())) or DISTANCES[(b.lower(), a.lower())]

    @server.tool()
    def distance_km(from_city: str, to_city: str) -> int:
        """Road distance in kilometres between two German cities."""
        return km(from_city, to_city)

    @server.tool()
    def travel_time_minutes(from_city: str, to_city: str, mode: str) -> int:
        """Travel time in minutes between two cities. mode is one of: truck, car, train."""
        return round(km(from_city, to_city) / {"truck": 70, "car": 100, "train": 130}[mode] * 60)

    @server.tool()
    def nearest_warehouse(city: str) -> str:
        """Name of the warehouse closest to a city."""
        return WAREHOUSES[city.lower()]

    @server.tool()
    def timezone_of(city: str) -> str:
        """IANA time zone name for a city."""
        return "Europe/Berlin"

    @server.tool()
    def country_of(city: str) -> str:
        """Country a city is in, as an English name."""
        return "Germany"

    @server.tool()
    def population_of(city: str) -> int:
        """Approximate number of inhabitants of a city."""
        return {"hamburg": 1_900_000, "munich": 1_500_000, "leipzig": 620_000, "berlin": 3_700_000}[city.lower()]

    return server


def all_servers() -> dict[str, MCPServer]:
    return {"calendar": calendar(), "inventory": inventory(), "geo": geo()}
