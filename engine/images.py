"""Photos for the home-page findings, with the credit each license requires.

Every image is from Wikimedia Commons, saved under web/img/ at web size. Only
public-domain or Creative Commons files: NBA game photography (Getty, NBAE,
ESPN) is not licensed for reuse, so none is used. CC BY-SA files need the
author, the license with a link, and a note of changes (the page crops them);
public-domain files are credited anyway.
"""

COMMONS = "https://commons.wikimedia.org/wiki/File:"

IMAGES = {
    "twenty_rebound_games": {
        "src": "/img/rebounding.jpg",
        "alt": "Dennis Rodman in a Detroit Pistons home uniform, number 10, running with the ball",
        "caption": "Dennis Rodman, Detroit Pistons, 1989",
        "author": "Uncredited photographer, Jackson Citizen Patriot",
        "license": "Public domain (published in the US in 1989 without a copyright notice)",
        "license_url": "https://commons.wikimedia.org/wiki/Template:PD-US-1989",
        "source": COMMONS + "Dennis_Rodman-Jackson_Citizen_Patriot-3_February_1989.jpg",
        "position": "50% 25%",
    },
    "forty_point_games": {
        "src": "/img/pts40.jpg",
        "alt": "Wilt Chamberlain in a Philadelphia Warriors jersey holding a sign reading 100",
        "caption": "Wilt Chamberlain after his 100-point game, March 2, 1962",
        "author": "Paul Vathis, Associated Press",
        "license": "Public domain (published in the US in 1962 without the formalities then required)",
        "license_url": "https://commons.wikimedia.org/wiki/Template:PD-US-no_notice",
        "source": COMMONS + "Wilt_Chamberlain_100_Point_Game_1962.jpg",
        "position": "45% 30%",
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
        "position": "48% 30%",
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
        "position": "62% 40%",
    },
}


def image_for(finding_id):
    return IMAGES.get(finding_id)
