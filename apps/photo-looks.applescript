-- Photo Looks: choose photos (or drop them on the app), choose a look and colours, get the pictures.
-- Build it with apps/build.sh. The app must stay in the photo-forge folder, next to the `photo` command.
property looks : {"Ethereal (one person, glowing hair, on black)", "Brutal (black and white grid poster)", "Fade (giant word behind the subject, photo fades into paper)", "Combo (foil engraving, liquid chrome, gold leaf, ribbed glass)", "Poster (sixteen poster styles)"}
property etherealTones : {"teal", "violet", "ember", "rose", "moss", "ice"}
property brutalTones : {"dark", "light", "yellow", "orange", "pink", "blue"}
property comboTones : {"foil", "chrome", "gold", "glass"}
property posterTones : {"gilded-folk", "soft-future", "field-theory", "data-poetry", "dream-digitalism", "type-riot", "paper-trail", "xerox-brutalism", "glue-theory", "ink-draft", "dot-matrix", "soft-science", "frame-error", "liminal-blur", "type-spectrum", "cloud-core"}
property fadeTones : {"from the photo", "red", "green", "blue", "black"}
property fadeColours : {"", "#a4170b", "#3f5a1c", "#123f7a", "#1a1715"}

on run
	try
		set them to choose file with prompt "Choose one or more photos" of type {"public.image"} with multiple selections allowed
	on error number -128
		return
	end try
	showChoices(them)
end run

on open them
	showChoices(them)
end open

on showChoices(them)
	try
		set picked to choose from list looks with title "Photo Looks" with prompt "Which look?" default items {item 1 of looks} OK button name "Next"
		if picked is false then return
		set look to "ethereal"
		if (item 1 of picked) starts with "Brutal" then set look to "brutal"
		if (item 1 of picked) starts with "Fade" then set look to "fade"
		if (item 1 of picked) starts with "Combo" then set look to "combo"
		if (item 1 of picked) starts with "Poster" then set look to "poster"
		if look is "fade" then
			set tones to fadeTones
			set hint to "Words, with a slash between them: giant word (4 to 6 letters) / text at the left / text at the right. Leave it empty for ready words."
		else if look is "combo" or look is "poster" then
			set tones to comboTones
			if look is "poster" then set tones to posterTones
			set hint to "Words, with a slash between them: title / small text / next small text. Leave it empty for ready words."
		else if look is "brutal" then
			set tones to brutalTones
			set hint to "Words, with a slash between them: big word / second word / date. Leave it empty for random words and today."
		else
			set tones to etherealTones
			set hint to "Words, with a slash between them: title / small line. Leave it empty for random words."
		end if
		if look is "fade" then
			set picked to choose from list tones with title "Photo Looks" with prompt "Colour of the word?" default items {item 1 of tones} OK button name "Next"
		else
			set picked to choose from list tones with title "Photo Looks" with prompt "Which ones? Hold cmd to take more than one." default items {item 1 of tones} OK button name "Next" with multiple selections allowed
		end if
		if picked is false then return
		set together to false
		if look is "brutal" and (count of them) > 1 then
			set r to display dialog "One poster with all " & (count of them) & " photos, or one poster for each?" with title "Photo Looks" buttons {"Cancel", "One each", "One with all"} default button "One with all" cancel button "Cancel"
			set together to button returned of r is "One with all"
		end if
		set r to display dialog hint default answer "" with title "Photo Looks" buttons {"Cancel", "Picture + Photoshop file", "Picture"} default button "Picture" cancel button "Cancel"
	on error number -128
		return
	end try
	set home to do shell script "dirname " & quoted form of POSIX path of (path to me)
	try
		display notification "About 15 seconds a photo" with title "Making it"
		set made to makePictures(home, look, them, picked, text returned of r, together, button returned of r is "Picture + Photoshop file")
		do shell script "open -R " & quoted form of (item 1 of made)
		do shell script "open " & quoted form of (item 1 of made)
	on error why
		display alert "That did not work" message why
	end try
end showChoices

on makePictures(home, look, them, picked, wordsText, together, withPsd)
	if look is "fade" then
		set flags to {"--word", "--one", "--two"}
	else if look is "combo" or look is "poster" then
		set flags to {"--title"}
	else if look is "brutal" then
		set flags to {"--word", "--second", "--date"}
	else
		set flags to {"--title", "--small"}
	end if
	set c to quoted form of (home & "/photo") & " " & look
	repeat with f in them
		set c to c & " " & quoted form of POSIX path of f
	end repeat
	if look is "fade" then
		repeat with i from 1 to count of fadeTones
			if item i of fadeTones is (item 1 of picked) as text and item i of fadeColours is not "" then set c to c & " --color " & quoted form of (item i of fadeColours)
		end repeat
	else
		set AppleScript's text item delimiters to ","
		set pickFlag to " --tone "
		if look is "combo" then set pickFlag to " --material "
		if look is "poster" then set pickFlag to " --style "
		set c to c & pickFlag & (picked as text)
	end if
	set AppleScript's text item delimiters to "/"
	set parts to text items of wordsText
	set AppleScript's text item delimiters to ""
	repeat with i from 1 to count of parts
		set w to do shell script "printf %s " & quoted form of (item i of parts) & " | sed 's/^ *//;s/ *$//'"
		if w is not "" and i ≤ (count of flags) then set c to c & " " & item i of flags & " " & quoted form of w
	end repeat
	if (look is "combo" or look is "poster") and (count of parts) > 1 then
		set AppleScript's text item delimiters to "/"
		set c to c & " --lines " & quoted form of ((items 2 thru -1 of parts) as text)
		set AppleScript's text item delimiters to ""
	end if
	if together then set c to c & " --together"
	if withPsd then set c to c & " --psd"
	set said to do shell script c & " 2>&1 < /dev/null"
	set made to {}
	repeat with l in paragraphs of said
		if l starts with "  /" then set end of made to text 3 thru -1 of l
	end repeat
	if made is {} then error said
	return made
end makePictures
