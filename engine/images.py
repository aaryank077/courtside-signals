"""Photos for the home-page findings, with the credit each license requires.

Every image is from Wikimedia Commons or the Library of Congress, saved under web/img/ at web size. Only
public-domain or Creative Commons files: NBA game photography (Getty, NBAE,
ESPN) is not licensed for reuse, so none is used. CC BY-SA files need the
author, the license with a link, and a note of changes (the page crops them);
public-domain files are credited anyway.
"""

COMMONS = "https://commons.wikimedia.org/wiki/File:"

# "position" is the CSS object-position for wide crops (the Explore cards'
# banner and the story's lead photo): set so faces land in the upper third.
# Rodman's face sits at about 58% across and 18% down; Curry's at 49%/15%; in
# the age photo LeBron is at 47%/13% and Curry at 76%/42%, so the crop keeps both.
IMAGES = {
    "twenty_rebound_games": {
        "src": "/img/rebounding.jpg",
        "alt": "Dennis Rodman in a Detroit Pistons home uniform, number 10, running with the ball",
        "caption": "Dennis Rodman, Detroit Pistons, 1989",
        "author": "Uncredited photographer, Jackson Citizen Patriot",
        "license": "Public domain (published in the US in 1989 without a copyright notice)",
        "license_url": "https://commons.wikimedia.org/wiki/Template:PD-US-1989",
        "source": COMMONS + "Dennis_Rodman-Jackson_Citizen_Patriot-3_February_1989.jpg",
        "position": "56% 3%",
    },
    "eight_three_games": {
        "src": "/img/fg3m8.jpg",
        "alt": "Stephen Curry in a Team USA uniform, number 4, on court at the 2024 Olympics",
        "caption": "Stephen Curry, Paris Olympics, 2024",
        "author": "Clément Bardot",
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "source": COMMONS + "Stephen_Curry,_Olympic_Games_2024.jpg",
        "changes": "cropped",
        "position": "50% 5%",
    },
    "stars_age": {
        "src": "/img/age.jpg",
        "alt": "LeBron James and Stephen Curry in Team USA uniforms on court at the 2024 Olympics",
        "caption": "LeBron James (39) and Stephen Curry (36), Paris Olympics, 2024",
        "author": "Clément Bardot",
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "source": COMMONS + "Curry_and_James,_Team_USA,_Olympic_Games_2024.jpg",
        "changes": "cropped",
        "position": "50% 12%",
    },
}


# stories whose subject changes (the breakouts leader, the team paradox) get
# the photo for whoever they're about, keyed "<story>:<subject>"; none if
# there isn't one. Barnes's face sits at about 68% across, 24% down; Bridges's
# at 48%, 18%.
IMAGES.update({
    "no_three": {
        "src": "/img/jordan-1997.jpg",
        "alt": "Michael Jordan in a red Chicago Bulls uniform, number 23, holding a ball at the free-throw line",
        "caption": "Michael Jordan, Chicago Bulls, 1997",
        "author": "Steve Lipofsky",
        "license": "CC BY-SA 3.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/3.0",
        "source": COMMONS + "Steve_Lipfosky_--_Michael_Jordan_(1997).jpg",
        "changes": "resized",
        "position": "57% 13%",     # face at about 57% across, 20% down
    },
    "breakouts:Scottie Barnes": {
        "src": "/img/breakout-barnes.jpg",
        "alt": "Scottie Barnes in a red Toronto Raptors uniform, number 4, dribbling up the court",
        "caption": "Scottie Barnes, Raptors at Wizards, October 12, 2021",
        "author": "All-Pro Reels",
        "license": "CC BY-SA 2.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/2.0",
        "source": COMMONS + "Scottie_Barnes,_Wizards_vs_Raptors_on_October_12,_2021.jpg",
        "changes": "resized",
        "position": "62% 18%",
    },
    "team_paradox:CHA": {
        "src": "/img/team-cha.jpg",
        "alt": "Miles Bridges in a teal Charlotte Hornets jersey, number 0",
        "caption": "Miles Bridges, Charlotte Hornets, 2019",
        "author": "Erik Drost",
        "license": "CC BY 2.0",
        "license_url": "https://creativecommons.org/licenses/by/2.0",
        "source": COMMONS + "Miles_Bridges_2019.jpg",
        "changes": "resized",
        "position": "50% 10%",
    },
})


IMAGES["expansion"] = {
    "src": "/img/las-vegas.jpg",
    "alt": "The Las Vegas Strip at night from the air, hotels lit in gold, blue and pink",
    "caption": "The Las Vegas Strip, 2009",
    "author": "Carol M. Highsmith, Library of Congress",
    "license": "Public domain (no known restrictions on publication)",
    "license_url": "https://www.loc.gov/rr/print/res/482_high.html",
    "source": "https://www.loc.gov/resource/highsm.04649/",
    "changes": "resized",
    "position": "50% 58%",         # the Strip and the Bellagio fountain, not the sky
}


def image_for(finding_id, subject=None):
    """The story's photo: its subject's if it has one ("breakouts:Scottie
    Barnes"), else the story's own, else None."""
    if subject and f"{finding_id}:{subject}" in IMAGES:
        return IMAGES[f"{finding_id}:{subject}"]
    return IMAGES.get(finding_id)
