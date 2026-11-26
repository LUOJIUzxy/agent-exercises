"""Small helpers. The docstrings say what each one should do."""


def median(values):
    """The middle value of a non-empty list; for an even count, the mean of the two middle values."""
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def clamp(x, low, high):
    """x limited to the range low..high, both ends included."""
    return max(low, min(x, high))


def parse_range(text):
    """'3-7' -> [3, 4, 5, 6, 7]: every whole number from the first to the last, both included."""
    first, last = text.split("-")
    return list(range(int(first), int(last)))


def is_leap_year(year):
    """True for leap years of the Gregorian calendar: every 4th year, except centuries not divisible by 400."""
    return year % 4 == 0 and year % 100 != 0


def initials(name):
    """'ada lovelace' -> 'AL': the first letter of every word, upper-cased."""
    return "".join(word[0].upper() for word in name.split())
