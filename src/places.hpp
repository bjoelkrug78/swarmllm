// Where a node says it is (docs/DESIGN.md, "Over the internet"; README, "Where the nodes are"): `--location Berlin` or `--location 52.5,13.4,Berlin`. A small table of large cities makes the first form work with nothing
// looked up and nothing sent anywhere; any other place is given as LAT,LON[,NAME] in degrees. Only about 11 km of precision is kept (the node rounds to 0.1 degree).
#pragma once
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace swarm::places {

struct City { const char* name; double lat, lon; };
inline const std::vector<City>& cities() {
  static const std::vector<City> v = {
    {"Berlin", 52.52, 13.40}, {"Hamburg", 53.55, 9.99}, {"Munich", 48.14, 11.58}, {"Frankfurt", 50.11, 8.68}, {"Cologne", 50.94, 6.96}, {"Stuttgart", 48.78, 9.18}, {"Dresden", 51.05, 13.74}, {"Leipzig", 51.34, 12.37},
    {"London", 51.51, -0.13}, {"Manchester", 53.48, -2.24}, {"Edinburgh", 55.95, -3.19}, {"Dublin", 53.35, -6.26}, {"Paris", 48.86, 2.35}, {"Lyon", 45.76, 4.84}, {"Madrid", 40.42, -3.70}, {"Barcelona", 41.39, 2.17},
    {"Lisbon", 38.72, -9.14}, {"Rome", 41.90, 12.50}, {"Milan", 45.46, 9.19}, {"Amsterdam", 52.37, 4.90}, {"Brussels", 50.85, 4.35}, {"Vienna", 48.21, 16.37}, {"Zurich", 47.37, 8.54}, {"Geneva", 46.20, 6.14},
    {"Prague", 50.08, 14.44}, {"Warsaw", 52.23, 21.01}, {"Budapest", 47.50, 19.04}, {"Bucharest", 44.43, 26.10}, {"Athens", 37.98, 23.73}, {"Istanbul", 41.01, 28.98}, {"Stockholm", 59.33, 18.07}, {"Oslo", 59.91, 10.75},
    {"Copenhagen", 55.68, 12.57}, {"Helsinki", 60.17, 24.94}, {"Reykjavik", 64.15, -21.94}, {"Moscow", 55.76, 37.62}, {"Kyiv", 50.45, 30.52}, {"New York", 40.71, -74.01}, {"Boston", 42.36, -71.06}, {"Washington", 38.91, -77.04},
    {"Chicago", 41.88, -87.63}, {"Toronto", 43.65, -79.38}, {"Montreal", 45.50, -73.57}, {"Vancouver", 49.28, -123.12}, {"Seattle", 47.61, -122.33}, {"San Francisco", 37.77, -122.42}, {"Los Angeles", 34.05, -118.24},
    {"San Diego", 32.72, -117.16}, {"Denver", 39.74, -104.99}, {"Dallas", 32.78, -96.80}, {"Houston", 29.76, -95.37}, {"Austin", 30.27, -97.74}, {"Atlanta", 33.75, -84.39}, {"Miami", 25.76, -80.19},
    {"Mexico City", 19.43, -99.13}, {"Sao Paulo", -23.55, -46.63}, {"Rio de Janeiro", -22.91, -43.17}, {"Buenos Aires", -34.60, -58.38}, {"Santiago", -33.45, -70.67}, {"Bogota", 4.71, -74.07}, {"Lima", -12.05, -77.04},
    {"Cairo", 30.04, 31.24}, {"Lagos", 6.52, 3.38}, {"Nairobi", -1.29, 36.82}, {"Johannesburg", -26.20, 28.05}, {"Cape Town", -33.92, 18.42}, {"Casablanca", 33.57, -7.59}, {"Dubai", 25.20, 55.27}, {"Tel Aviv", 32.09, 34.78},
    {"Tehran", 35.69, 51.39}, {"Karachi", 24.86, 67.00}, {"Mumbai", 19.08, 72.88}, {"Delhi", 28.61, 77.21}, {"Bangalore", 12.97, 77.59}, {"Dhaka", 23.81, 90.41}, {"Bangkok", 13.76, 100.50}, {"Singapore", 1.35, 103.82},
    {"Jakarta", -6.21, 106.85}, {"Kuala Lumpur", 3.14, 101.69}, {"Hong Kong", 22.32, 114.17}, {"Shanghai", 31.23, 121.47}, {"Beijing", 39.90, 116.41}, {"Shenzhen", 22.54, 114.06}, {"Taipei", 25.03, 121.57},
    {"Seoul", 37.57, 126.98}, {"Tokyo", 35.68, 139.69}, {"Osaka", 34.69, 135.50}, {"Manila", 14.60, 120.98}, {"Sydney", -33.87, 151.21}, {"Melbourne", -37.81, 144.96}, {"Perth", -31.95, 115.86}, {"Auckland", -36.85, 174.76},
  };
  return v;
}
inline std::string norm(const std::string& s) {   // lower case, one space between words, '_' and '-' as spaces
  std::string o; bool sp = true; for (char c : s) { if (c == '_' || c == '-' || c == ' ' || c == '\t') { if (!sp) o += ' '; sp = true; } else { o += (char)tolower((unsigned char)c); sp = false; } }
  while (!o.empty() && o.back() == ' ') o.pop_back(); return o;
}
// "LAT,LON[,NAME]" or a city -> the form the node takes ("LAT,LON,NAME" with two decimals); "" if it is neither (or the numbers are out of range).
inline std::string parse(const std::string& in) {
  double la = 0, lo = 0; char nm[200] = ""; const int got = sscanf(in.c_str(), "%lf,%lf,%199[^\n]", &la, &lo, nm);
  if (got >= 2 && !std::isnan(la) && !std::isnan(lo)) {
    if (la < -90 || la > 90 || lo < -180 || lo > 180) return "";
    char b[64]; snprintf(b, sizeof b, "%.2f,%.2f", la, lo); std::string name = got >= 3 ? nm : ""; while (!name.empty() && name.front() == ' ') name.erase(0, 1);
    return std::string(b) + (name.empty() ? "" : "," + name);
  }
  std::string q = in; const size_t c = q.find(','); if (c != std::string::npos) q.resize(c);   // "Berlin, Germany": the city before the comma
  q = norm(q); if (q.empty()) return "";
  for (auto& city : cities()) if (norm(city.name) == q) { char b[64]; snprintf(b, sizeof b, "%.2f,%.2f,", city.lat, city.lon); return std::string(b) + city.name; }
  return "";
}

}  // namespace swarm::places
