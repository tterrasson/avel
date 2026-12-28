// Sums are relative to the first element: the mean of values that are close
// together but far from zero would otherwise lose the digits telling them apart.
var origin = 0.0;
{
    let {{index}} = 0u;
    origin = {{read}};
}
var sum = 0.0;
for (var {{index}} = {{first}}; {{index}} < {{depth}}u; {{index}} += {{step}}) {
    sum += avel_difference({{read}}, origin);
}
let mean = {{sum}} / {{depth_f32}};
