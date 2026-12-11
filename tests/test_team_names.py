from src.team_names import TeamResolver, normalize


def resolver():
    r = TeamResolver()
    for n in ["Man United", "Man City", "Liverpool", "Nott'm Forest", "Wolves", "Tottenham"]:
        r.add_canonical(n, "England")
    for n in ["Real Madrid", "Ath Madrid", "Ath Bilbao", "Barcelona", "Betis"]:
        r.add_canonical(n, "Spain")
    for n in ["Bayern Munich", "Dortmund", "M'gladbach"]:
        r.add_canonical(n, "Germany")
    r.manual[(normalize("Club Atlético de Madrid"), "Spain")] = "Ath Madrid"
    return r


def test_normalize():
    assert normalize("Real Madrid CF") == "real madrid"
    assert normalize("FC Bayern München") == "bayern munich"
    assert normalize("Man United") == "manchester united"
    assert normalize("Manchester United FC") == "manchester united"


def test_exact_and_normalized():
    r = resolver()
    assert r.resolve("Liverpool", "England").method == "exact"
    m = r.resolve("Manchester United FC", "England")
    assert (m.team, m.method) == ("Man United", "normalized")
    assert r.resolve("FC Bayern München", "Germany").team == "Bayern Munich"
    assert r.resolve("Real Madrid CF", "Spain").team == "Real Madrid"


def test_city_and_united_never_mixed():
    r = resolver()
    assert r.resolve("Manchester City FC", "England").team == "Man City"


def test_manual_alias_wins():
    r = resolver()
    assert r.resolve("Club Atlético de Madrid", "Spain").team == "Ath Madrid"


def test_country_is_respected_and_unknown_is_new():
    r = resolver()
    m = r.resolve("PFC Ludogorets Razgrad", "Bulgaria")
    assert m.method == "new" and m.team == "PFC Ludogorets Razgrad"
    # Mismo nombre en otro país no se confunde
    assert r.resolve("Barcelona", "Ecuador").method == "new"
    assert any(x["method"] == "new" for x in r.report)


def test_containment_unique_only():
    r = resolver()
    r.add_canonical("Leverkusen", "Germany")
    m = r.resolve("Bayer Leverkusen", "Germany")
    assert (m.team, m.method) == ("Leverkusen", "contained")
    assert r.resolve("Tottenham Hotspur FC", "England").team == "Tottenham"
    # "Athletic" coincide con dos equipos españoles: no se adivina
    r.add_canonical("Athletic Madrid", "Spain")
    r.add_canonical("Athletic Bilbao", "Spain")
    assert r.resolve("Athletic", "Spain").method == "new"
