async function perform(tab) {
  try {
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["player.js"] });
    chrome.action.setBadgeText({ tabId: tab.id, text: "" });
  } catch {
    // Browser pages and the add-on store don't let extensions in.
    chrome.action.setBadgeText({ tabId: tab.id, text: "no" });
  }
}
chrome.action.onClicked.addListener(perform);
