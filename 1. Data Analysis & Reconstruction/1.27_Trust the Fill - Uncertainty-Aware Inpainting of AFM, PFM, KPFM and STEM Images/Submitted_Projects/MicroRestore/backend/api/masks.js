import {endpoint} from '../utils/response.js';
import {postMask,getMask} from '../controllers/imageController.js';
export default endpoint({POST:postMask,GET:getMask});
