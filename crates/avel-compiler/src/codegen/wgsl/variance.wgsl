let base = {{base}};
{{mean}}
var squares = 0.0;
for (var r = {{first}}; r < {{depth}}u; r += {{step}}) {
    let delta = {{centered}};
    squares += delta * delta;
}
let total = {{squares}};
if ({{owner}}) {
    let k = {{out_index}};
    {{store}}
}
