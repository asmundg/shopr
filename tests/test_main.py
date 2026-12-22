"""Tests for the main shopr business logic."""

import json

import pytest
from pytest_httpx import HTTPXMock

from shopr.main import (
    DEFAULT_SCORE,
    SETTLED,
    Scores,
    item_key,
    lookup_candidates,
    train,
    get_train_set,
    order_list,
    populate_shopping_list,
    parse_item_quantity,
    format_item_with_quantity,
    Prefs,
)
from shopr.trello import (
    Card,
    Checklist,
    ChecklistItem,
    TrelloClient,
    ROOT,
)


class TestScores:
    """Tests for the Scores store."""

    def test_empty_scores_returns_default(self) -> None:
        """Test getting a missing item returns default score."""
        scores = Scores()
        assert scores.lookup("missing") == DEFAULT_SCORE

    def test_initialized_with_data(self) -> None:
        """Test initializing with existing data."""
        scores = Scores({"milk": 500.0})
        assert scores.lookup("milk") == 500.0

    def test_missing_key_returns_default(self) -> None:
        """Test that unknown items return default score."""
        scores = Scores({"milk": 500.0})
        assert scores.lookup("bread") == DEFAULT_SCORE

    def test_name_variants_share_one_entry(self) -> None:
        """Test quantity, casing and tag variants resolve to the same item."""
        scores = Scores({"melk 2": 400.0})

        assert scores.lookup("melk 3") == 400.0
        assert scores.lookup("Melk") == 400.0
        assert scores.lookup("melk (2L)") == 400.0
        assert scores.lookup("melk [unsorted]") == 400.0

    def test_update_overwrites_variant_of_same_item(self) -> None:
        """Test that retraining a variant replaces rather than duplicates."""
        scores = Scores({"melk 2": 400.0})
        scores.update("melk 3", 450.0)

        assert scores.as_dict() == {"melk 3": [450.0, SETTLED]}

    def test_variants_in_a_stored_file_collapse_to_one_rank(self) -> None:
        """Test that a file holding several names for one item yields one rank.

        The persisted name is a label, not the identity, so a store that
        accumulated "melk 2" and "melk 3" resolves to a single score rather
        than ranking the same item twice.
        """
        scores = Scores({"melk 2": 100.0, "brod": 500.0, "melk 3": 900.0})

        assert scores.as_dict() == {
            "melk 3": [900.0, SETTLED],
            "brod": [500.0, SETTLED],
        }
        assert scores.lookup("melk 2") == 900.0
        assert scores.lookup("melk") == 900.0

    def test_persists_raw_names_not_derived_keys(self) -> None:
        """Test that the serialized form keeps the name it was trained on.

        Storing the derived key instead would discard the information needed
        to re-derive it, orphaning every score whenever normalization changes.
        """
        scores = Scores()
        scores.update("Frossen Koriander (2 poser)", 700.0)

        assert scores.as_dict() == {
            "Frossen Koriander (2 poser)": [700.0, SETTLED]
        }

    def test_survives_a_normalization_change(self, monkeypatch) -> None:
        """Test that changing normalization re-derives instead of orphaning.

        This is the regression that broke live ranking: scores.json held
        derived keys, so tightening lookup_candidates stranded 48% of them
        and lookups silently returned unrelated items' scores.
        """
        import sys

        main_module = sys.modules["shopr.main"]

        scores = Scores()
        scores.update("2 Frosne Blabaer", 250.0)
        saved = json.loads(json.dumps(scores.as_dict()))

        # Normalization now also discards a descriptor it used to keep.
        monkeypatch.setattr(
            main_module, "STOPWORDS", main_module.STOPWORDS | {"frosne"}
        )

        reloaded = Scores(saved)
        assert reloaded.lookup("Blabaer") == 250.0
        assert reloaded.lookup("2 Frosne Blabaer") == 250.0

    def test_plainest_name_wins_when_stored_names_collapse(self) -> None:
        """Test that the bare item's score survives a merge with its variants."""
        scores = Scores({"Havremelk": 996.0, "havremelk 3 pk": 209.0})

        assert scores.lookup("Havremelk x2") == 996.0

    def test_training_count_survives_a_round_trip(self) -> None:
        """Test that a stored file keeps how settled each item is."""
        scores = Scores()
        scores.update("milk", 500.0, 2)

        reloaded = Scores(json.loads(json.dumps(scores.as_dict())))
        assert reloaded.lookup("milk") == 500.0
        assert reloaded.trained("milk") == 2

    def test_name_with_no_identifying_words_is_not_stored(self) -> None:
        """Test that a name that normalizes to nothing is ignored."""
        scores = Scores()
        scores.update("500 g", 300.0)

        assert scores.as_dict() == {}
        assert scores.lookup("500 g") == DEFAULT_SCORE

    def test_contains_reports_trained_items(self) -> None:
        """Test membership drives the [unsorted] tag in order_list."""
        scores = Scores({"milk": 500.0})

        assert "Milk (1L)" in scores
        assert "Bread" not in scores


class TestParseItemQuantity:
    """Tests for parse_item_quantity function."""

    def test_item_without_quantity(self) -> None:
        """Test parsing item without quantity defaults to 1."""
        assert parse_item_quantity("eggs") == ("eggs", 1)

    def test_item_with_quantity(self) -> None:
        """Test parsing item with quantity."""
        assert parse_item_quantity("eggs 2") == ("eggs", 2)

    def test_item_with_larger_quantity(self) -> None:
        """Test parsing item with larger quantity."""
        assert parse_item_quantity("milk 10") == ("milk", 10)

    def test_multi_word_item_with_quantity(self) -> None:
        """Test parsing multi-word item with quantity."""
        assert parse_item_quantity("whole milk 3") == ("whole milk", 3)

    def test_item_with_non_numeric_suffix(self) -> None:
        """Test that non-numeric suffix is kept in name."""
        assert parse_item_quantity("eggs large") == ("eggs large", 1)

    def test_strips_whitespace(self) -> None:
        """Test that whitespace is stripped."""
        assert parse_item_quantity("  eggs  ") == ("eggs", 1)
        assert parse_item_quantity("  eggs 2  ") == ("eggs", 2)


class TestFormatItemWithQuantity:
    """Tests for format_item_with_quantity function."""

    def test_quantity_one_no_suffix(self) -> None:
        """Test that quantity 1 doesn't add suffix."""
        assert format_item_with_quantity("eggs", 1) == "eggs"

    def test_quantity_greater_than_one_adds_suffix(self) -> None:
        """Test that quantity > 1 adds suffix."""
        assert format_item_with_quantity("eggs", 2) == "eggs 2"
        assert format_item_with_quantity("eggs", 3) == "eggs 3"
        assert format_item_with_quantity("milk", 10) == "milk 10"


class TestLookupCandidates:
    """Tests for lookup_candidates function."""

    def test_simple_name(self) -> None:
        """Test simple single-word name."""
        assert lookup_candidates("Milk") == ["milk"]

    def test_multi_word(self) -> None:
        """Test multi-word name returns sorted words."""
        assert lookup_candidates("Hvit Brød") == ["brød", "hvit"]

    def test_strips_unsorted_tag(self) -> None:
        """Test that [unsorted] tag is removed."""
        assert lookup_candidates("Milk [unsorted]") == ["milk"]

    def test_strips_numbers_and_parens(self) -> None:
        """Test that numbers, units, and parentheses are removed."""
        assert lookup_candidates("Milk (2L)") == ["milk"]

    def test_normalizes_whitespace(self) -> None:
        """Test that extra whitespace is normalized."""
        assert lookup_candidates("  Hvit   Brød  ") == ["brød", "hvit"]

    def test_strips_unit_with_no_space(self) -> None:
        """Test that a unit glued to a number doesn't survive as a word."""
        assert lookup_candidates("Yogurt (500g)") == ["yogurt"]

    def test_strips_descriptor_stopwords(self) -> None:
        """Test that non-identifying descriptors are filtered out."""
        assert lookup_candidates("Fresh Basil") == ["basil"]
        assert lookup_candidates("Fresh Cilantro") == ["cilantro"]

    @pytest.mark.parametrize(
        "name", ["sitron 3 stk", "sitron 2 pk", "sitron x3", "sitron?"]
    )
    def test_strips_quantity_words(self, name: str) -> None:
        """Test that how many to buy does not make it a different item."""
        assert lookup_candidates(name) == lookup_candidates("sitron")

    def test_leaves_words_intact(self) -> None:
        """Test that common groceries survive stemming unchanged.

        A dictionary lemmatizer replaced these with unrelated words
        (brød -> bry, vann -> vinne) and merged havremelk with havremel.
        """
        assert lookup_candidates("Brød") == ["brød"]
        assert lookup_candidates("Vann") == ["vann"]
        assert lookup_candidates("Havremelk") == ["havremelk"]

    def test_merges_singular_and_plural(self) -> None:
        """Test that inflected forms of one item resolve to the same key."""
        assert lookup_candidates("Bananer") == lookup_candidates("banan")
        assert lookup_candidates("Cherrytomater") == lookup_candidates("cherrytomat")
        assert lookup_candidates("Appelsiner") == lookup_candidates("appelsin")
        assert lookup_candidates("Pærer") == lookup_candidates("pære")

    def test_merges_inflection_inside_multi_word_names(self) -> None:
        """Test that inflected descriptors also collapse."""
        assert lookup_candidates("2 røde paprika") == lookup_candidates("paprika rød")
        assert lookup_candidates("hvite bønner") == lookup_candidates("bønne hvit")

    def test_keeps_distinct_groceries_apart(self) -> None:
        """Test that stemming does not collapse different items."""
        assert lookup_candidates("Havremelk") != lookup_candidates("Havremel")
        assert lookup_candidates("Vann") != lookup_candidates("Vin")
        assert lookup_candidates("Brød") != lookup_candidates("Bær")

    def test_strips_extra_punctuation(self) -> None:
        """Test that hyphens and commas are treated as separators."""
        assert lookup_candidates("Low-Fat Milk") == ["fat", "low", "milk"]


class TestLookup:
    """Tests for score lookup."""

    def test_no_score_returns_default(self) -> None:
        """Test that missing items return default score."""
        scores = Scores()
        assert scores.lookup("Unknown Item") == DEFAULT_SCORE

    def test_exact_match(self) -> None:
        """Test exact match on the full item."""
        scores = Scores({"Whole Milk": 500.0})
        assert scores.lookup("milk whole") == 500.0

    def test_word_order_does_not_matter(self) -> None:
        """Test that the key is order independent."""
        scores = Scores({"Whole Milk": 500.0})
        assert scores.lookup("Milk, Whole") == 500.0

    def test_does_not_borrow_score_from_a_different_item(self) -> None:
        """Test that a shared word does not leak a score between items.

        Returning a neighbour's score here is what scattered the live
        ranking: "salt og pepper" inherited "potetgull"'s position.
        """
        scores = Scores({"Chicken Broth": 100.0, "Chicken Thighs": 700.0})

        assert scores.lookup("Chicken Stock") == DEFAULT_SCORE
        assert scores.lookup("Chicken") == DEFAULT_SCORE
        assert scores.lookup("Beef Broth") == DEFAULT_SCORE

    def test_training_one_item_does_not_move_its_neighbours(self) -> None:
        """Test that scoring an item leaves items sharing a word alone."""
        scores = Scores({"Green Apples": 200.0})
        scores.update("Green Beans", 900.0)

        assert scores.lookup("Green Apples") == 200.0


class TestTrain:
    """Tests for train function."""

    def test_train_updates_scores_based_on_position(self) -> None:
        """Test that training updates scores based on item positions."""
        checklist = Checklist(
            id="checklist1",
            name="Shopping",
            checkItems=[
                ChecklistItem(
                    id="item1",
                    idChecklist="checklist1",
                    name="Milk",
                    pos=1000,  # First in store
                ),
                ChecklistItem(
                    id="item2",
                    idChecklist="checklist1",
                    name="Bread",
                    pos=2000,  # Second in store
                ),
            ],
        )
        old_scores = Scores()

        new_scores = train(checklist, old_scores)

        # Milk (pos=1000) should have lower score than Bread (pos=2000)
        # Lower score = earlier in the store
        milk_score = new_scores.lookup("Milk")
        bread_score = new_scores.lookup("Bread")
        assert milk_score < bread_score

    def test_train_preserves_relative_ordering(self) -> None:
        """Test that multiple items maintain relative ordering after training."""
        checklist = Checklist(
            id="checklist1",
            name="Shopping",
            checkItems=[
                ChecklistItem(id="1", idChecklist="c", name="First", pos=100),
                ChecklistItem(id="2", idChecklist="c", name="Second", pos=200),
                ChecklistItem(id="3", idChecklist="c", name="Third", pos=300),
            ],
        )

        new_scores = train(checklist, Scores())

        first = new_scores.lookup("First")
        second = new_scores.lookup("Second")
        third = new_scores.lookup("Third")

        assert first < second < third

    def test_train_does_not_mutate_old_scores(self) -> None:
        """Test that training returns new Scores, not mutating old."""
        old_scores = Scores({"milk": 500.0})
        checklist = Checklist(
            id="c1",
            name="Test",
            checkItems=[
                ChecklistItem(id="1", idChecklist="c1", name="Milk", pos=100),
                ChecklistItem(id="2", idChecklist="c1", name="Bread", pos=200),
            ],
        )

        new_scores = train(checklist, old_scores)

        # Old scores should be unchanged
        assert old_scores.lookup("milk") == 500.0
        assert "bread" not in old_scores
        # New scores should have bread
        assert "bread" in new_scores


def ordered(names: list[str]) -> Checklist:
    """Checklist holding the names in the given order."""
    return Checklist(
        id="c",
        checkItems=[
            ChecklistItem(id=name, idChecklist="c", name=name, pos=pos)
            for pos, name in enumerate(names, start=1)
        ],
    )


class TestTrainStepSize:
    """How far one training may move an item."""

    # Twenty settled items, 100 points apart: aaa at 0 up to ttt at 1900.
    NAMES = [f"{chr(97 + i) * 3}" for i in range(20)]
    STORE = {name: i * 100.0 for i, name in enumerate(NAMES)}

    def shifts(self, names: list[str]) -> dict[str, float]:
        """Score change per known item after training on names."""
        before = Scores(self.STORE)
        after = train(ordered(names), before)
        return {n: after.lookup(n) - before.lookup(n) for n in self.NAMES}

    def test_new_item_moves_further_than_settled_item(self) -> None:
        """Test that steps shrink as an item gets trained."""
        steps = []
        for count in (1, 3, SETTLED, SETTLED * 5):
            scores = Scores({"milk": [1000.0, count], "bread": [1000.0, count]})
            after = train(ordered(["milk", "bread"]), scores)
            steps.append(after.lookup("bread") - 1000.0)

        assert steps == [8.0, 4.0, 2.0, 2.0]

    def test_small_misplacement_keeps_small_steps(self) -> None:
        """Test that swapping neighbours barely moves settled items."""
        names = self.NAMES.copy()
        names[4], names[5] = names[5], names[4]

        assert max(abs(s) for s in self.shifts(names).values()) < 10

    def test_relocated_item_takes_full_steps(self) -> None:
        """Test that an item far from its old place moves a long way."""
        names = self.NAMES.copy()
        names.append(names.pop(2))

        assert self.shifts(names)["ccc"] > 300

    @pytest.mark.parametrize("group", [1, 4])
    def test_relocated_items_do_not_drag_the_ones_they_pass(self, group) -> None:
        """Test that settled items shift as if the movers were not listed."""
        movers, stayed = self.NAMES[:group], self.NAMES[group:]

        with_movers = self.shifts(stayed + movers)
        without = self.shifts(stayed)
        for name in stayed:
            assert with_movers[name] == pytest.approx(without[name])

    def test_new_items_do_not_drag_the_ones_they_follow(self) -> None:
        """Test that unknown items at the end leave settled items alone."""
        new = [f"new{c}" for c in "abcdefgh"]

        assert self.shifts(self.NAMES + new) == pytest.approx(
            self.shifts(self.NAMES)
        )

    def test_new_items_do_not_make_known_items_look_misplaced(self) -> None:
        """Test that the arbitrary starting score is no evidence of a move."""
        new = [f"new{c}" for c in "abcdefghijklmnopqrst"]
        after = train(ordered(new + self.NAMES), Scores(self.STORE))

        assert all(after.trained(name) > 1 for name in self.NAMES)

    def test_relocated_shelf_works_its_way_to_the_new_place(self) -> None:
        """Test that a dozen trainings undo most of a shelf move."""
        names = self.NAMES[4:16] + self.NAMES[:4] + self.NAMES[16:]

        def wrong_pairs(scores: Scores) -> int:
            values = [scores.lookup(name) for name in names]
            return sum(a > b for i, a in enumerate(values) for b in values[i:])

        scores = Scores(self.STORE)
        assert wrong_pairs(scores) == 48
        for _ in range(12):
            scores = train(ordered(names), scores)

        assert wrong_pairs(scores) < 12


@pytest.fixture
def prefs() -> Prefs:
    """Create test preferences."""
    return Prefs({
        "key": "test_key",
        "token": "test_token",
        "board": "board123",
        "trainLabel": "train",
        "orderLabel": "order",
        "populateLabel": "populate",
        "availableList": "available123",
        "selectedList": "selected123",
    })


@pytest.fixture
def trello_client() -> TrelloClient:
    """Create a TrelloClient for testing."""
    return TrelloClient(key="test_key", token="test_token")


class TestGetTrainSet:
    """Tests for get_train_set function."""

    async def test_returns_checklists_from_cards_with_train_label(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that only checklists from cards with train label are returned."""
        card_with_label = Card(
            id="card1",
            idBoard="board123",
            name="Card with train label",
            idChecklists=["checklist1"],
            labels=[{"id": "l1", "name": "train"}],
        )
        card_without_label = Card(
            id="card2",
            idBoard="board123",
            name="Card without train label",
            idChecklists=["checklist2"],
            labels=[],
        )
        checklist = Checklist(
            id="checklist1",
            name="Shopping",
            checkItems=[
                ChecklistItem(id="item1", idChecklist="checklist1", name="Milk", pos=1000),
            ],
        )

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[card_with_label.model_dump(), card_without_label.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist1?key=test_key&token=test_token",
            json=checklist.model_dump(),
        )

        result = await get_train_set(trello_client, prefs)

        assert len(result) == 1
        assert result[0].id == "checklist1"

    async def test_returns_empty_when_no_train_labels(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that empty list is returned when no cards have train label."""
        card = Card(
            id="card1",
            idBoard="board123",
            name="Card without label",
            idChecklists=["checklist1"],
            labels=[],
        )

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[card.model_dump()],
        )

        result = await get_train_set(trello_client, prefs)

        assert result == []


class TestOrderList:
    """Tests for order_list function."""

    async def test_updates_item_positions_based_on_scores(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that items are reordered based on their scores."""
        scores = Scores({"bread": 200.0, "milk": 100.0})

        card = Card(
            id="card1",
            idBoard="board123",
            name="Shopping List",
            idChecklists=["checklist1"],
            labels=[{"id": "l1", "name": "order"}],
        )
        checklist = Checklist(
            id="checklist1",
            name="Items",
            checkItems=[
                ChecklistItem(id="item1", idChecklist="checklist1", name="Bread", pos=1000),
                ChecklistItem(id="item2", idChecklist="checklist1", name="Milk", pos=2000),
            ],
        )

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[card.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist1?key=test_key&token=test_token",
            json=checklist.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/card1/checklist/checklist1/checkItem/item1?key=test_key&token=test_token",
            method="PUT",
            json={"id": "item1"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/card1/checklist/checklist1/checkItem/item2?key=test_key&token=test_token",
            method="PUT",
            json={"id": "item2"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/card1?key=test_key&token=test_token",
            json=card.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/card1/idLabels/l1?key=test_key&token=test_token",
            method="DELETE",
            json={},
        )

        await order_list(trello_client, scores, prefs)

        # Verify the update calls were made
        requests = httpx_mock.get_requests()
        put_requests = [r for r in requests if r.method == "PUT"]
        assert len(put_requests) == 2

    async def test_adds_unsorted_tag_to_unknown_items(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that items without scores get [unsorted] tag added."""
        scores = Scores()  # Empty scores

        card = Card(
            id="card1",
            idBoard="board123",
            name="Shopping List",
            idChecklists=["checklist1"],
            labels=[{"id": "l1", "name": "order"}],
        )
        checklist = Checklist(
            id="checklist1",
            name="Items",
            checkItems=[
                ChecklistItem(id="item1", idChecklist="checklist1", name="Unknown Item", pos=1000),
            ],
        )

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[card.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist1?key=test_key&token=test_token",
            json=checklist.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/card1/checklist/checklist1/checkItem/item1?key=test_key&token=test_token",
            method="PUT",
            json={"id": "item1"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/card1?key=test_key&token=test_token",
            json=card.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/card1/idLabels/l1?key=test_key&token=test_token",
            method="DELETE",
            json={},
        )

        await order_list(trello_client, scores, prefs)

        # Check that the PUT request included the [unsorted] tag
        requests = httpx_mock.get_requests()
        put_requests = [r for r in requests if r.method == "PUT"]
        assert len(put_requests) == 1

        body = json.loads(put_requests[0].content)
        assert "[unsorted]" in body["name"]


class TestPopulateShoppingList:
    """Tests for populate_shopping_list function."""

    async def test_populates_from_selected_recipes(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that items from selected recipes are added to shopping list."""
        populate_card = Card(
            id="populate_card",
            idBoard="board123",
            name="Shopping List",
            idChecklists=["target_checklist"],
            labels=[{"id": "l1", "name": "populate"}],
        )
        recipe_card = Card(
            id="recipe1",
            idBoard="board123",
            name="Pasta Recipe",
            idChecklists=["recipe_checklist"],
            labels=[],
        )
        recipe_checklist = Checklist(
            id="recipe_checklist",
            name="Ingredients",
            checkItems=[
                ChecklistItem(id="i1", idChecklist="recipe_checklist", name="Pasta", pos=1),
                ChecklistItem(id="i2", idChecklist="recipe_checklist", name="Tomatoes", pos=2),
            ],
        )
        new_item1 = ChecklistItem(id="new_item1", idChecklist="target_checklist", name="Pasta", pos=1)
        new_item2 = ChecklistItem(id="new_item2", idChecklist="target_checklist", name="Tomatoes", pos=2)

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[populate_card.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/lists/selected123/cards?key=test_key&token=test_token",
            json=[recipe_card.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/recipe_checklist?key=test_key&token=test_token",
            json=recipe_checklist.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/target_checklist/checkItems?key=test_key&token=test_token",
            method="POST",
            json=new_item1.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/target_checklist/checkItems?key=test_key&token=test_token",
            method="POST",
            json=new_item2.model_dump(),
        )
        # Mock getting checklist again for resetting checkmarks
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/recipe_checklist?key=test_key&token=test_token",
            json=recipe_checklist.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe1?key=test_key&token=test_token",
            method="PUT",
            json={"id": "recipe1"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card?key=test_key&token=test_token",
            json=populate_card.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card/idLabels/l1?key=test_key&token=test_token",
            method="DELETE",
            json={},
        )

        await populate_shopping_list(trello_client, prefs)

        requests = httpx_mock.get_requests()
        post_requests = [r for r in requests if r.method == "POST"]
        assert len(post_requests) == 2

        posted_names = [json.loads(r.content)["name"] for r in post_requests]
        assert "Pasta" in posted_names
        assert "Tomatoes" in posted_names

    async def test_merges_duplicate_items(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that duplicate items are merged with quantities."""
        populate_card = Card(
            id="populate_card",
            idBoard="board123",
            name="Shopping List",
            idChecklists=["target_checklist"],
            labels=[{"id": "l1", "name": "populate"}],
        )
        recipe1 = Card(
            id="recipe1",
            idBoard="board123",
            name="Recipe 1",
            idChecklists=["checklist1"],
            labels=[],
        )
        recipe2 = Card(
            id="recipe2",
            idBoard="board123",
            name="Recipe 2",
            idChecklists=["checklist2"],
            labels=[],
        )
        checklist1 = Checklist(
            id="checklist1",
            name="Ingredients",
            checkItems=[
                ChecklistItem(id="i1", idChecklist="checklist1", name="Milk", pos=1),
            ],
        )
        checklist2 = Checklist(
            id="checklist2",
            name="Ingredients",
            checkItems=[
                ChecklistItem(id="i2", idChecklist="checklist2", name="milk", pos=1),  # lowercase duplicate
            ],
        )
        new_item = ChecklistItem(id="new_item", idChecklist="target_checklist", name="milk 2", pos=1)

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[populate_card.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/lists/selected123/cards?key=test_key&token=test_token",
            json=[recipe1.model_dump(), recipe2.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist1?key=test_key&token=test_token",
            json=checklist1.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist2?key=test_key&token=test_token",
            json=checklist2.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/target_checklist/checkItems?key=test_key&token=test_token",
            method="POST",
            json=new_item.model_dump(),
        )
        # Mock getting checklists again for resetting checkmarks
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist1?key=test_key&token=test_token",
            json=checklist1.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist2?key=test_key&token=test_token",
            json=checklist2.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe1?key=test_key&token=test_token",
            method="PUT",
            json={"id": "recipe1"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe2?key=test_key&token=test_token",
            method="PUT",
            json={"id": "recipe2"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card?key=test_key&token=test_token",
            json=populate_card.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card/idLabels/l1?key=test_key&token=test_token",
            method="DELETE",
            json={},
        )

        await populate_shopping_list(trello_client, prefs)

        # Only one item should have been added with merged quantity
        # The casing should match the first occurrence ("Milk")
        requests = httpx_mock.get_requests()
        post_requests = [r for r in requests if r.method == "POST"]
        assert len(post_requests) == 1
        posted_name = json.loads(post_requests[0].content)["name"]
        assert posted_name == "Milk 2"

    async def test_merges_items_with_explicit_quantities(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that items with explicit quantities are merged correctly (e.g., 'eggs' + 'eggs 2' = 'eggs 3')."""
        populate_card = Card(
            id="populate_card",
            idBoard="board123",
            name="Shopping List",
            idChecklists=["target_checklist"],
            labels=[{"id": "l1", "name": "populate"}],
        )
        recipe1 = Card(
            id="recipe1",
            idBoard="board123",
            name="Recipe 1",
            idChecklists=["checklist1"],
            labels=[],
        )
        recipe2 = Card(
            id="recipe2",
            idBoard="board123",
            name="Recipe 2",
            idChecklists=["checklist2"],
            labels=[],
        )
        checklist1 = Checklist(
            id="checklist1",
            name="Ingredients",
            checkItems=[
                ChecklistItem(id="i1", idChecklist="checklist1", name="eggs", pos=1),
            ],
        )
        checklist2 = Checklist(
            id="checklist2",
            name="Ingredients",
            checkItems=[
                ChecklistItem(id="i2", idChecklist="checklist2", name="eggs 2", pos=1),
            ],
        )
        new_item = ChecklistItem(id="new_item", idChecklist="target_checklist", name="eggs 3", pos=1)

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[populate_card.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/lists/selected123/cards?key=test_key&token=test_token",
            json=[recipe1.model_dump(), recipe2.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist1?key=test_key&token=test_token",
            json=checklist1.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist2?key=test_key&token=test_token",
            json=checklist2.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/target_checklist/checkItems?key=test_key&token=test_token",
            method="POST",
            json=new_item.model_dump(),
        )
        # Mock getting checklists again for resetting checkmarks
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist1?key=test_key&token=test_token",
            json=checklist1.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/checklist2?key=test_key&token=test_token",
            json=checklist2.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe1?key=test_key&token=test_token",
            method="PUT",
            json={"id": "recipe1"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe2?key=test_key&token=test_token",
            method="PUT",
            json={"id": "recipe2"},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card?key=test_key&token=test_token",
            json=populate_card.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card/idLabels/l1?key=test_key&token=test_token",
            method="DELETE",
            json={},
        )

        await populate_shopping_list(trello_client, prefs)

        # Only one item should have been added with merged quantity (1 + 2 = 3)
        requests = httpx_mock.get_requests()
        post_requests = [r for r in requests if r.method == "POST"]
        assert len(post_requests) == 1
        posted_name = json.loads(post_requests[0].content)["name"]
        assert posted_name == "eggs 3"

    async def test_creates_checklist_if_none_exists(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that a new checklist is created if card has none."""
        populate_card = Card(
            id="populate_card",
            idBoard="board123",
            name="Shopping List",
            idChecklists=[],  # No checklists
            labels=[{"id": "l1", "name": "populate"}],
        )
        new_checklist = Checklist(id="new_checklist", name="Shopping List", checkItems=[])

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[populate_card.model_dump()],
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/lists/selected123/cards?key=test_key&token=test_token",
            json=[],  # No recipes
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card/checklists?key=test_key&token=test_token",
            method="POST",
            json=new_checklist.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card?key=test_key&token=test_token",
            json=populate_card.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card/idLabels/l1?key=test_key&token=test_token",
            method="DELETE",
            json={},
        )

        await populate_shopping_list(trello_client, prefs)

        requests = httpx_mock.get_requests()
        post_requests = [r for r in requests if r.method == "POST"]
        assert len(post_requests) == 1

        body = json.loads(post_requests[0].content)
        assert body["name"] == "Shopping List"

    async def test_skips_checked_items_and_resets_checkmarks(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that checked items are skipped and checkmarks are reset when moving cards back."""
        populate_card = Card(
            id="populate_card",
            idBoard="board123",
            name="Shopping List",
            idChecklists=["target_checklist"],
            labels=[{"id": "l1", "name": "populate"}],
        )
        recipe_card = Card(
            id="recipe1",
            idBoard="board123",
            name="Recipe",
            idChecklists=["recipe_checklist"],
            labels=[],
        )
        recipe_checklist = Checklist(
            id="recipe_checklist",
            name="Ingredients",
            checkItems=[
                ChecklistItem(id="i1", idChecklist="recipe_checklist", name="Pasta", pos=1, state="incomplete"),
                ChecklistItem(id="i2", idChecklist="recipe_checklist", name="Tomatoes", pos=2, state="complete"),  # Checked
                ChecklistItem(id="i3", idChecklist="recipe_checklist", name="Cheese", pos=3, state="incomplete"),
                ChecklistItem(id="i4", idChecklist="recipe_checklist", name="Garlic", pos=4, state="complete"),  # Checked
            ],
        )
        new_item1 = ChecklistItem(id="new_item1", idChecklist="target_checklist", name="Pasta", pos=1)
        new_item2 = ChecklistItem(id="new_item2", idChecklist="target_checklist", name="Cheese", pos=2)

        # Mock getting board cards
        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[populate_card.model_dump()],
        )
        # Mock getting selected recipes
        httpx_mock.add_response(
            url=f"{ROOT}/1/lists/selected123/cards?key=test_key&token=test_token",
            json=[recipe_card.model_dump()],
        )
        # Mock getting recipe checklist (first time for gathering items)
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/recipe_checklist?key=test_key&token=test_token",
            json=recipe_checklist.model_dump(),
        )
        # Mock adding unchecked items to target checklist
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/target_checklist/checkItems?key=test_key&token=test_token",
            method="POST",
            json=new_item1.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/target_checklist/checkItems?key=test_key&token=test_token",
            method="POST",
            json=new_item2.model_dump(),
        )
        # Mock getting recipe checklist again (for resetting checkmarks)
        httpx_mock.add_response(
            url=f"{ROOT}/1/checklists/recipe_checklist?key=test_key&token=test_token",
            json=recipe_checklist.model_dump(),
        )
        # Mock updating checked items to reset them
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe1/checklist/recipe_checklist/checkItem/i2?key=test_key&token=test_token",
            method="PUT",
            json={},
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe1/checklist/recipe_checklist/checkItem/i4?key=test_key&token=test_token",
            method="PUT",
            json={},
        )
        # Mock moving card back to available list
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/recipe1?key=test_key&token=test_token",
            method="PUT",
            json={"id": "recipe1"},
        )
        # Mock getting card and removing label
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card?key=test_key&token=test_token",
            json=populate_card.model_dump(),
        )
        httpx_mock.add_response(
            url=f"{ROOT}/1/cards/populate_card/idLabels/l1?key=test_key&token=test_token",
            method="DELETE",
            json={},
        )

        await populate_shopping_list(trello_client, prefs)

        # Verify only unchecked items were added (Pasta and Cheese, not Tomatoes or Garlic)
        requests = httpx_mock.get_requests()
        post_requests = [r for r in requests if r.method == "POST" and "checkItems" in str(r.url)]
        assert len(post_requests) == 2
        posted_names = [json.loads(r.content)["name"] for r in post_requests]
        assert "Pasta" in posted_names
        assert "Cheese" in posted_names
        assert "Tomatoes" not in posted_names
        assert "Garlic" not in posted_names

        # Verify checked items were reset
        put_requests = [r for r in requests if r.method == "PUT" and "checkItem" in str(r.url)]
        assert len(put_requests) == 2
        # Verify the state was set to incomplete
        for r in put_requests:
            body = json.loads(r.content)
            assert body["state"] == "incomplete"

    async def test_does_nothing_without_populate_label(
        self,
        trello_client: TrelloClient,
        prefs: Prefs,
        httpx_mock: HTTPXMock,
    ) -> None:
        """Test that cards without populate label are ignored."""
        card = Card(
            id="card1",
            idBoard="board123",
            name="Some Card",
            idChecklists=[],
            labels=[{"id": "l1", "name": "other_label"}],
        )

        httpx_mock.add_response(
            url=f"{ROOT}/1/boards/board123/cards?key=test_key&token=test_token",
            json=[card.model_dump()],
        )

        await populate_shopping_list(trello_client, prefs)

        # Only the board cards request should have been made
        requests = httpx_mock.get_requests()
        assert len(requests) == 1
        assert "boards/board123/cards" in str(requests[0].url)
