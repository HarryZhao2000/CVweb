"""Compatibility paths used by the original printed contact-card QR code."""

CARD_PATH = "/card/e3bef08809e7e633d2a9e232/"
LEGACY_CONTACT_ROUTES = {
    "/connect": CARD_PATH,
    "/connect/index.html": CARD_PATH,
    "/connect/contact.bin": CARD_PATH + "contact.bin",
}
