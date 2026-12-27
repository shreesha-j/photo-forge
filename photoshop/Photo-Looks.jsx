// Photo Looks, inside Photoshop.  File > Scripts > Browse... and choose this file.
// Pick a look, a colour or style and one or more photos; the layered file opens ready to change. Everything happens on this Mac.
#target photoshop
(function (given) {
    var root = new File($.fileName).parent.parent.fsName;                         // the photo-forge folder
    var looks = {
        "Ethereal": {cmd: "ethereal", tones: ["teal", "violet", "ember", "rose", "moss", "ice"], fields: ["Title", "Small line"], flags: ["--title", "--small"], many: false},
        "Brutal": {cmd: "brutal", tones: ["dark", "light", "yellow", "orange", "pink", "blue"], fields: ["Big word", "Second word", "Date"], flags: ["--word", "--second", "--date"], many: true},
        "Fade": {cmd: "fade", tones: ["from the photo", "red", "green", "blue", "black"], hex: {"red": "#a4170b", "green": "#3f5a1c", "blue": "#123f7a", "black": "#1a1715"}, fields: ["Giant word", "Text left", "Text right"], flags: ["--word", "--one", "--two"], many: false},
        "Combo": {cmd: "combo", pick: "--material", tones: ["foil", "chrome", "gold", "glass"], fields: ["Title", "Small text", "Small text 2"], flags: ["--title", "--lines"], many: false},
        "Poster": {cmd: "poster", pick: "--style", tones: ["gilded-folk", "soft-future", "field-theory", "data-poetry", "dream-digitalism", "type-riot", "paper-trail", "xerox-brutalism", "glue-theory", "ink-draft", "dot-matrix", "soft-science", "frame-error", "liminal-blur", "type-spectrum", "cloud-core"], fields: ["Title", "Small text", "Small text 2"], flags: ["--title", "--lines"], many: false}
    };
    var look, tone, words = [], photos = [], i;
    function q(t) { return "'" + String(t).replace(/'/g, "'\\''") + "'"; }
    if (given && given.length > 2) {                                              // called by another script: look, colour, words with a slash, photo, photo...
        look = looks[given[0]]; tone = given[1]; words = given[2] ? given[2].split("/") : [];
        for (i = 3; i < given.length; i++) { photos.push(new File(given[i])); }
    } else {
        var names = ["Ethereal", "Brutal", "Fade", "Combo", "Poster"], d = new Window("dialog", "Photo Looks"), a, b, g, box = [], tags = [];
        d.alignChildren = "fill";
        g = d.add("group"); g.add("statictext", undefined, "Look"); a = g.add("dropdownlist", undefined, names);
        g = d.add("group"); g.add("statictext", undefined, "Colour or style"); b = g.add("dropdownlist", undefined, looks.Ethereal.tones);
        for (i = 0; i < 3; i++) { g = d.add("group"); tags[i] = g.add("statictext", undefined, "Second word"); box[i] = g.add("edittext", undefined, ""); box[i].characters = 22; }
        d.add("statictext", undefined, "Empty words are chosen for you. Next you pick the photo.");
        g = d.add("group"); g.alignment = "right"; g.add("button", undefined, "Cancel", {name: "cancel"}); g.add("button", undefined, "Choose photo...", {name: "ok"});
        a.onChange = function () {
            var l = looks[a.selection.text], n;
            b.removeAll(); for (n = 0; n < l.tones.length; n++) { b.add("item", l.tones[n]); } b.selection = 0;
            for (n = 0; n < 3; n++) { tags[n].text = l.fields[n] || ""; box[n].enabled = n < l.fields.length; }
        };
        a.selection = 0; a.onChange();
        if (d.show() != 1) { return "cancelled"; }
        look = looks[a.selection.text]; tone = b.selection.text;
        for (i = 0; i < look.fields.length; i++) { words.push(box[i].text); }
        var f = File.openDialog(look.many ? "Choose one photo, or up to four for one poster" : "Choose a photo", undefined, look.many);
        if (!f) { return "cancelled"; }
        photos = f instanceof Array ? f : [f];
    }
    var run = q(root + "/photo") + " " + look.cmd + " --layers" + (look.hex ? (look.hex[tone] ? " --color " + q(look.hex[tone]) : "") : " " + (look.pick || "--tone") + " " + tone) + (look.many && photos.length > 1 ? " --together" : "");
    for (i = 0; i < photos.length; i++) { run += " " + q(photos[i].fsName); }
    if (look.pick && words.length > 1) { words = [words[0], words.slice(1).join("/")]; if (!words[1].replace(/[\s\/]/g, "")) { words.pop(); } }      // all small texts go in one flag
    for (i = 0; i < words.length && i < look.flags.length; i++) {
        var w = words[i].replace(/^\s+|\s+$/g, "");
        if (w) { run += " " + look.flags[i] + " " + q(w); }
    }
    var note = new File(Folder.temp.fsName + "/photo-looks-" + new Date().getTime() + ".txt");
    app.system(run + " > " + q(note.fsName) + " 2>&1 < /dev/null");
    note.encoding = "UTF-8"; note.open("r"); var said = note.read(); note.close(); note.remove();
    var hit = said.match(/^\s*(\/.*build\.jsx)\s*$/m);
    if (!hit) { if (!given || given.length < 3) { alert("That did not work:\n" + said.slice(-600)); } return "error: " + said.slice(-600); }
    return $.evalFile(new File(hit[1]));
})(typeof arguments == "undefined" ? null : arguments);
