# shopr

Trello-based shopping list sorter

## Requirements

- Python 3.13 or later

## Installation

```bash
pip install -r requirements.txt
```

Or using pip directly:

```bash
pip install httpx elote
```

## Configuration

Create a `.trello.json` file with your Trello API credentials:

```json
{
  "token": "your-trello-token",
  "key": "your-trello-api-key",
  "board": "your-board-id",
  "trainLabel": "train",
  "orderLabel": "order",
  "populateLabel": "populate",
  "availableList": "available-recipes-list-id",
  "selectedList": "selected-recipes-list-id"
}
```

### Error Monitoring (Optional)

Shopr supports [Sentry](https://sentry.io) integration for error monitoring and alerting. To enable Sentry:

1. Create a Sentry account and project at [sentry.io](https://sentry.io)
2. Get your DSN from your Sentry project settings
3. Set the `SENTRY_DSN` environment variable:

```bash
export SENTRY_DSN="your-sentry-dsn-here"
```

Optionally, you can also set the environment name:

```bash
export SENTRY_ENVIRONMENT="production"  # or "development", "staging", etc.
```

When Sentry is enabled, errors and exceptions will be automatically reported to your Sentry dashboard, allowing you to track and debug issues in production.

## Usage

Run the shopr application:

```bash
python shopr.py
```

List all lists on your board (to get list IDs):

```bash
python shopr.py --list-ids
```

### Run as a service

Each run handles the labelled cards once and exits. `shopr.service` repeats it every 10 seconds and starts it at boot. It
expects the repo in `/home/azureuser/shopr` and uv from the `astral-uv` snap.

Stop any other loop that runs shopr first, and let its round finish. Two copies overwrite each other's `scores.json`.

```bash
[ -e /etc/shopr.env ] || sudo install -m 600 /dev/null /etc/shopr.env
sudoedit /etc/shopr.env   # SENTRY_DSN=your-sentry-dsn-here, or leave it empty
sudo cp shopr.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now shopr
journalctl -u shopr -f
```

`git pull` takes effect on the next round.

## Features

- **Training**: Uses ELO ranking to learn item preferences based on checklist ordering
- **Ordering**: Automatically sorts shopping list items based on learned preferences
- **Recipe Management**: Populate shopping lists from selected recipe cards

## How it Works

1. Mark cards with the `train` label to teach shopr about your preferred shopping order
2. Mark cards with the `order` label to automatically sort their checklists
3. Add recipe cards to the selected list and mark a card with the `populate` label to create a shopping list from recipes

The application learns from your manual ordering and applies that knowledge to automatically sort future lists.

Each training moves an item less than the one before, so the order settles. When a known item turns up on the wrong side of
more than 40% of the other known items on the list, shopr takes it as moved in the store and lets it move freely again. New
and moved items do not affect the scores of the items they pass.

Scores are stored in `scores.json` as `{"item name": [score, times trained]}`.
