// Places (src/places.hpp): a city or LAT,LON[,NAME] becomes the canonical "LAT,LON,NAME"; anything else is refused.
#include <cstdio>
#include "../src/places.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main() {
  CHECK(places::parse("Berlin") == "52.52,13.40,Berlin"); CHECK(places::parse("berlin") == "52.52,13.40,Berlin"); CHECK(places::parse("  BERLIN ") == "52.52,13.40,Berlin"); CHECK(places::parse("Berlin, Germany") == "52.52,13.40,Berlin");
  CHECK(places::parse("new_york") == "40.71,-74.01,New York"); CHECK(places::parse("Rio-de-Janeiro") == "-22.91,-43.17,Rio de Janeiro"); CHECK(places::parse("Sao Paulo") == "-23.55,-46.63,Sao Paulo");
  CHECK(places::parse("52.5,13.4") == "52.50,13.40"); CHECK(places::parse("52.5,13.4,Berlin") == "52.50,13.40,Berlin"); CHECK(places::parse("-33.9,151.2,Sydney, Australia") == "-33.90,151.20,Sydney, Australia");
  CHECK(places::parse("91,0").empty()); CHECK(places::parse("0,181").empty()); CHECK(places::parse("-90,-180") == "-90.00,-180.00"); CHECK(places::parse("90,180") == "90.00,180.00");
  CHECK(places::parse("Atlantis").empty()); CHECK(places::parse("").empty()); CHECK(places::parse(",").empty()); CHECK(places::parse("nan,nan").empty());
  for (auto& c : places::cities()) { CHECK(places::parse(c.name) != ""); CHECK(c.lat >= -90 && c.lat <= 90 && c.lon >= -180 && c.lon <= 180); }
  if (fails) { printf("%d of %d place checks FAILED\n", fails, checks); return 1; }
  printf("places: %d checks passed (%zu cities, coordinates, ranges, refusals)\nall places tests passed\n", checks, places::cities().size()); return 0;
}
